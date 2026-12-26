"""
This .py script evaluates the effect of using multiple healthy training collections 
as references for scoring test collections.
This is prepared for SI Section S4.4.
Compare each healthy training collection with the test collection at time t.

For KL-Base and KL-Emb, compute AUC-PR separately for each healthy reference.
Compare these values with the AUC-PR obtained by taking the median KL score
across all references at each test time step.

Run `python SI_S4_4_one_training_collection_vs_test.py --case gearbox` from this directory.
Omit --case to run all four cases. Use --check to validate inputs without training.
"""

import argparse
import importlib
import pickle
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve
from score_worker_old import mle_safe, to_strict_simplex
from util import kl_dirichlet, nml_code_length

ROOT = Path(__file__).resolve().parent
CASES = {
    "generator": ("generator_t0.87", "T06_test_generator_30var.csv", "Generator"),
    "gearbox": ("gearbox_t0.875", "T01_test_gearbox_30var.csv", "Gearbox"),
    "trans2017": ("trans2017_t0.87", "T01_test_transformer_30var_2017.csv", "Transformer\n6 months"),
    "transformer": ("transformer_t0.84", "T01_test_transformer_30var.csv", "Transformer\n18 months"),
}
METHODS = ("KL-Base", "KL-Emb")


def read_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def inputs(args, case):
    folder, filename, _ = CASES[case]
    directory = args.graphs / folder
    train = read_pickle(directory / "train/graphs.pkl")
    test = read_pickle(directory / "test/graphs.pkl")
    windows = read_pickle(directory / "test/windows.pkl")
    data = pd.read_csv(args.data / filename)
    width = len(train[0])
    threshold = float(folder.rsplit("_t", 1)[1])
    rebuild = case == "generator" and args.rebuild_generator
    if case == "generator" and len(data) == 4628 and windows[-1][1] == 4596:
        print("Generator: rebuilding test graphs in memory for all 4628 CSV rows.", flush=True)
        rebuild = True
    if not rebuild and (len(test) != len(data)-width+1 or
                        list(windows) != [(i, i+width) for i in range(len(test))]):
        raise ValueError(f"{case}: saved windows cover {windows[-1][1]} rows, CSV has "
                         f"{len(data)}. Supply matching data or use --rebuild-generator for generator.")
    # Verify label alignment against the actual edges, including shifted CSV variants.
    builder = importlib.import_module("1_save_cosine_graphs_with_sigmoid")
    stats = read_pickle(directory / "standardize_stats.pkl")
    columns = read_pickle(directory / "test/columns.pkl")
    x = builder.apply_standardizer(data[columns].to_numpy(float), stats["mean"], stats["std"])
    if not np.isfinite(x).all():
        raise ValueError(f"{case}: nonfinite features")
    weighted = nx.is_weighted(next(g for g in test if g.number_of_edges()))
    if rebuild:
        test, windows = builder.build_window_graphs(x, width, 1, "cosine_row", threshold, weighted)
    else:
        for graph, (start, end) in zip(test, windows):
            sim = builder.similarity_matrix(x[start:end], "cosine_row")
            np.fill_diagonal(sim, 0)
            expected = np.where(sim >= threshold, sim if weighted else 1, 0)
            if not np.allclose(nx.to_numpy_array(graph), expected):
                raise ValueError(f"{case}: test graph and CSV differ at window {start}")
    if len(train) < args.h or len(test) < args.h:
        raise ValueError("Insufficient graphs for h")
    # Windows are zero-based, end-exclusive. End equals the 1-based sample number.
    ends = np.array([end for _, end in windows[args.h-1:]])
    labels = data.iloc[ends-1][["Timestamp_clean", "health"]].copy()
    labels.index = ends
    labels.index.name = "sample"
    labels["evaluate"] = ends >= args.start
    if set(labels.loc[labels.evaluate, "health"]) != {0, 1}:
        raise ValueError(f"{case}: evaluation needs both binary classes")
    print(case, filename, "K =", len(train)//args.h, "scores =", len(ends),
          "evaluated =", labels.evaluate.sum(), "rebuilt =", rebuild, flush=True)
    return train, test, labels


def distances(train, test, h, include_mdl=False):
    """Compute raw K-by-T scores with the same pooled fits as score_one_h."""
    references = [to_strict_simplex(np.array(train[i:i+h]))
                  for i in range(0, len(train)-h+1, h)]
    parameters = [mle_safe(rows) for rows in references]
    kl = np.empty((len(references), len(test)-h+1))
    if include_mdl:
        mdl = np.empty_like(kl)
        ref_lengths = [nml_code_length(alpha, h) for alpha in parameters]
    for i in range(kl.shape[1]):
        window = to_strict_simplex(np.array(test[i:i+h]))
        current = mle_safe(window)
        kl[:, i] = [kl_dirichlet(current, ref) for ref in parameters]
        if include_mdl:
            test_length = nml_code_length(current, h)
            for k, rows in enumerate(references):
                pooled = mle_safe(np.vstack([rows, window]))
                mdl[k, i] = nml_code_length(pooled, 2*h) - ref_lengths[k] - test_length
            if (i+1) % 250 == 0:
                print(f"Scored {i+1}/{kl.shape[1]} test collections", flush=True)
    scores = {"KL": kl}
    if include_mdl:
        scores["MDL"] = mdl
    for criterion, matrix in scores.items():
        if not np.isfinite(matrix).all():
            raise ValueError(f"Nonfinite {criterion} scores")
    return scores


def evaluate(matrix, labels):
    mask = labels.evaluate.to_numpy()
    y = labels.health.to_numpy()[mask]
    scores = np.vstack([matrix, np.median(matrix, axis=0)])
    values = []
    for series in scores:
        precision, recall, _ = precision_recall_curve(y, series[mask])
        values.append(auc(recall, precision))
    return values


def run_seed(args, case, seed, out):
    train, test, labels = inputs(args, case)
    step = importlib.import_module("3_run_graphs")
    vectors = step.embed_all(train, test, args.epochs, 24, 12, seed)
    out.mkdir(parents=True, exist_ok=True)
    labels.to_csv(out / "timestamps.csv")
    rows = []
    for variant, suffix in (("Base", "_org_simplex"), ("Emb", "_simplex")):
        scores = distances(vectors["all_train_vecs"+suffix], vectors["test_vecs"+suffix],
                           args.h, args.include_mdl)
        for criterion, matrix in scores.items():
            method = f"{criterion}-{variant}"
            np.save(out / f"{method}.npy", matrix)
            for index, value in enumerate(evaluate(matrix, labels)):
                reference = index+1 if index < len(matrix) else 0
                rows.append((case, seed, method, reference, value))
    pd.DataFrame(rows, columns=["case", "seed", "method", "reference", "auc_pr"]).to_csv(
        out / "metrics.csv", index=False)


def report(results, cases, out):
    # Reference 0 denotes the pointwise median. Average AUC-PR after scoring each seed.
    results.to_csv(out / "per_seed.csv", index=False)
    means = results.groupby(["case", "method", "reference"]).auc_pr.mean()
    means.to_csv(out / "mean_auc_pr.csv")
    summary = []
    methods = list(METHODS)
    if "MDL-Base" in results.method.values:
        methods.extend(["MDL-Base", "MDL-Emb"])
    height = len(methods) // 2
    fig, panels = plt.subplots(height, 2, figsize=(11, 4.6*height))
    axes = panels.ravel()
    rng = np.random.default_rng(42)
    for ax, method in zip(axes, methods):
        for pos, case in enumerate(cases, 1):
            series = means.loc[case, method]
            values = series.drop(0).to_numpy()
            summary.append([case, method, len(values), *np.percentile(values, [0,25,50,75,100]), series[0]])
            box = ax.boxplot(values, positions=[pos], widths=.55, showfliers=False,
                             medianprops={"color": "#1565C0", "linewidth": 2})
            ax.scatter(pos+rng.uniform(-.18,.18,len(values)), values, color="grey", s=14, alpha=.65)
            ax.scatter(pos, series[0], marker="D", color="firebrick", zorder=4)
        ax.set_xticks(range(1,len(cases)+1), [CASES[c][2] for c in cases])
        ax.set(title=method, ylabel="AUC-PR")
        ax.margins(y=0.12)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    fig.legend([axes[0].collections[0], box["medians"][0], axes[0].collections[1]],
               ["Individual reference", "Median of individual AUC-PR values", "Median selection(original method)"],
               loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0,.09,1,1))
    fig.savefig(out / "references.pdf")
    plt.close(fig)
    pd.DataFrame(summary, columns=["case","method","K","min","q1","median","q3","max",
                                   "median_aggregation"]).to_csv(out / "summary.csv",index=False)
    transformers = [c for c in cases if c.startswith("trans")]
    if transformers:
        fig, axes = plt.subplots(len(methods), len(transformers), squeeze=False, figsize=(5*len(transformers), 3*len(methods)))
        for col, case in enumerate(transformers):
            for ax, method in zip(axes[:,col], methods):
                series = means.loc[case,method]
                ax.scatter(series.index[1:], series.iloc[1:], color="grey", s=15)
                ax.axhline(series[0], color="firebrick", linestyle="--")
                ax.set(title=CASES[case][2].replace("\n"," ")+" · "+method,
                       ylabel="AUC-PR")
                ax.margins(y=0.12)
                ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            axes[-1,col].set_xlabel("Training collection index")
        fig.tight_layout()
        fig.savefig(out / "transformer_index.pdf")
        plt.close(fig)


def main(include_mdl=False):
    default_output = "reference_results_mdl" if include_mdl else "reference_results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs",type=Path,default=ROOT/"_graphs")
    parser.add_argument("--data",type=Path,default=ROOT.parent/"data")
    parser.add_argument("--out",type=Path,default=ROOT/default_output)
    parser.add_argument("--case",choices=CASES,nargs="+",default=list(CASES))
    parser.add_argument("--seeds",type=int,nargs="+",default=list(range(42,47)))
    parser.add_argument("--epochs",type=int,default=500)
    parser.add_argument("--h",type=int,default=20)
    parser.add_argument("--start",type=int,default=80,help="First evaluated sample, one-based")
    parser.add_argument("--rebuild-generator",action="store_true")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--worker",nargs=2,help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.include_mdl = include_mdl
    if min(args.start,args.h,args.epochs)<1:
        parser.error("start, h and epochs must be positive")
    if args.worker:
        case, seed = args.worker
        run_seed(args,case,int(seed),args.out/case/seed)
    else:
        for case in args.case:
            inputs(args,case)
        if not args.check:
            frames = []
            for case in args.case:
                for seed in args.seeds:
                    # Isolate TensorFlow sessions and flags for independent initializations.
                    subprocess.run([sys.executable,*sys.argv,"--worker",case,str(seed)],check=True)
                    frames.append(pd.read_csv(args.out/case/str(seed)/"metrics.csv"))
            report(pd.concat(frames,ignore_index=True),args.case,args.out)


if __name__ == "__main__":
    main()
