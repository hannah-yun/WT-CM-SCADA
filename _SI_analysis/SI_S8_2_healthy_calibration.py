"""
Calibrate anomaly detection thresholds using only healthy training data.
This script is intended for running SI Section S8.2

Reserve the final segment of the healthy training series for calibration
and fit the model on the preceding observations. By default, the calibration
segment has as many rows as the test set. Use --cal-size to change its length.

For each method, take the median score across healthy references at each
time step. Use the maximum of these calibration scores as the threshold.
Raise an alarm when the test score reaches or exceeds that threshold.

Run one case and seed per process, for example:
    python SI_S8_2_healthy_calibration.py --case gearbox --seed 42

Use --check to validate inputs without training or --no-include-mdl for KL only.
"""
import argparse
import fcntl
import hashlib
import pickle
import importlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (auc, confusion_matrix, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score)

builder = importlib.import_module("1_save_cosine_graphs_with_sigmoid")
analysis = importlib.import_module("4_reference_analysis")
# Turbine, CSV suffix, window size, graph threshold, calibration rows.
cases = {
    "generator": ("T06", "generator_30var", 26, 0.87, 4628),
    "gearbox": ("T01", "gearbox_30var", 24, 0.875, 1440),
    "trans2017": ("T01", "transformer_30var_2017", 25, 0.87, 1296),
    "transformer": ("T01", "transformer_30var", 27, 0.84, 1296),
}
root = Path(__file__).resolve().parent


def load(args):
    turbine, suffix, width, threshold, _ = cases[args.case]
    train, test = [
        pd.read_csv(args.data / f"{turbine}_{split}_{suffix}.csv")
        for split in ("train", "test")
    ]
    for frame in (train, test):
        times = pd.to_datetime(frame["Timestamp_clean"], format="mixed")
        if not times.is_monotonic_increasing or (frame is test and not times.is_unique):
            raise ValueError("Expected chronological timestamps and unique test times")
    if pd.Timestamp(train.Timestamp_clean.iloc[-1]) >= pd.Timestamp(test.Timestamp_clean.iloc[0]):
        raise ValueError("Training must precede testing")
    if "health" in train and not train.health.eq(0).all():
        raise ValueError("Training CSV contains unhealthy or missing labels")
    if not test.health.isin([0, 1]).all():
        raise ValueError("Expected binary test labels")
    columns = train.columns.drop(["Timestamp_clean", "health"], errors="ignore")
    if len(columns) != 30 or set(columns) != set(test.columns)-{"Timestamp_clean", "health"}:
        raise ValueError("Expected 30 matching SCADA features")
    if args.cal_size is None:
        args.cal_size = len(test)
    first = width + args.h - 1
    if not first <= args.cal_size <= len(train)-width*args.h:
        raise ValueError(f"cal-size must be between {first} and {len(train)-width*args.h}")
    if len(test) < max(first, args.start + 1):
        raise ValueError("Insufficient test data")
    fit = train.iloc[:-args.cal_size]
    calibration = train.iloc[-args.cal_size:]
    if fit.Timestamp_clean.iloc[-1] == calibration.Timestamp_clean.iloc[0]:
        raise ValueError("Repeated timestamp at calibration boundary. Adjust --cal-size.")
    print(args.case, "fit:", len(fit), "calibration:", len(calibration),
          "test:", len(test), "valid calibration scores:", len(calibration)-first+1)
    return fit, calibration, test, columns, width, threshold



def evaluate_scores(y, scores, alarm):
    """AUCs use continuous test scores; classification uses calibration cutoff."""
    if len(y) == 0:
        raise ValueError("No test samples in the evaluation interval")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, alarm, average="binary", zero_division=0)
    if len(np.unique(y)) == 2:
        roc_auc = roc_auc_score(y, scores)
        pr_precision, pr_recall, _ = precision_recall_curve(y, scores)
        pr_auc = auc(pr_recall, pr_precision)
    else:
        # Both ranking metrics require both classes for this evaluation table.
        roc_auc = pr_auc = np.nan
    tn, fp, fn, tp = confusion_matrix(y, alarm, labels=[0, 1]).ravel()
    return dict(roc_auc=roc_auc, pr_auc=pr_auc, f1=f1, recall=recall,
                precision=precision, tn=tn, fp=fp, fn=fn, tp=tp)


def run(args, out):
    fit, calibration, test, columns, width, threshold = load(args)
    values = [frame[columns].to_numpy(float) for frame in (fit, calibration, test)]
    if not all(np.isfinite(x).all() for x in values):
        raise ValueError("Input features must be finite before graph construction")
    mean, std = builder.fit_standardizer(values[0])
    pd.DataFrame({"feature": columns, "mean": mean.ravel(), "std": std.ravel()}).to_csv(
        out / "standardization.csv", index=False)
    digest = hashlib.sha256(Path(builder.__file__).read_bytes())
    for x in values:
        digest.update(str(x.shape).encode())
        digest.update(x.tobytes())
    digest.update(repr(list(columns)).encode())
    folder = (args.graphs / args.case / f"w{width}_t{threshold:g}_cal{args.cal_size}"
              / digest.hexdigest()[:16])
    folder.parent.mkdir(parents=True, exist_ok=True)
    splits = ("train", "calibration", "test")
    # Publish all three splits together, even when several seed jobs start at once.
    with folder.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not folder.exists():
            settings = dict(window_size=width, method="cosine_row", threshold=threshold, weighted=False)
            with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
                for split, x in zip(splits, values):
                    x = builder.apply_standardizer(x, mean, std)
                    if split == "train":
                        graphs, windows = builder.build_nonoverlapping_window_graphs(x, **settings)
                    else:
                        graphs, windows = builder.build_window_graphs(x, step_size=1, **settings)
                    builder.save_split(temp, split, graphs, windows, list(columns))
                    del graphs
                Path(temp).rename(folder)
    print("Graph directory:", folder, flush=True)
    if args.graphs_only:
        return
    def read_graphs(split):
        with (folder / split / "graphs.pkl").open("rb") as stream:
            return pickle.load(stream)

    training, cal_graphs, test_graphs = map(read_graphs, splits)

    # One fit. Each graph is transformed independently with frozen weights.
    step = importlib.import_module("3_run_graphs")
    vectors = step.embed_all(training, cal_graphs + test_graphs, args.epochs, 24, 12, args.seed)
    boundary = len(cal_graphs)

    def score(frame, selection):
        # Separate slices prevent collections spanning the calibration/test boundary.
        result = frame[["Timestamp_clean"]].iloc[width+args.h-2:].copy()
        result["sample"] = np.arange(width+args.h-1, len(frame)+1)
        for variant, suffix in (("Base", "_org_simplex"), ("Emb", "_simplex")):
            matrices = analysis.distances(vectors["all_train_vecs"+suffix],
                                          vectors["test_vecs"+suffix][selection],
                                          args.h, args.include_mdl)
            for criterion, matrix in matrices.items():
                result[f"{criterion}-{variant}"] = np.median(matrix, axis=0)
        return result

    cal = score(calibration, slice(None, boundary))
    predictions = score(test, slice(boundary, None))
    predictions["health"] = test.health
    save_results(args, out, cal, predictions, width, threshold, len(fit), len(calibration))


def save_results(args, out, cal, predictions, width, threshold, fit_rows, cal_rows):
    methods = cal.columns.drop(["Timestamp_clean", "sample"])
    # Each method uses its largest healthy calibration score as the alarm cutoff.
    cutoffs = cal[methods].max()
    cal.to_csv(out / "calibration_scores.csv", index=False)
    cutoffs.rename("threshold").to_csv(out / "thresholds.csv", index_label="method")
    # sample is one-based, so index 80 corresponds to sample 81.
    predictions["evaluate"] = predictions["sample"] > args.start
    rows = []
    for method, cutoff in cutoffs.items():
        flag = method + "_alarm"
        predictions[flag] = (predictions[method] >= cutoff).astype(int)
        evaluated = predictions.loc[predictions.evaluate]
        y = evaluated.health
        metrics = evaluate_scores(y, evaluated[method], evaluated[flag])
        rows.append(dict(case=args.case, seed=args.seed, method=method, w=width,
                         graph_threshold=threshold, h=args.h, fit_rows=fit_rows,
                         calibration_rows=cal_rows, calibration_scores=len(cal),
                         calibration_rule="maximum", eval_start=args.start, threshold=cutoff, evaluated=len(y),
                         **metrics))
    predictions.to_csv(out / "test_scores.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    table = summary[["case", "seed", "method", "roc_auc", "pr_auc", "f1", "recall", "precision"]]
    table.to_csv(out / "metrics_table.csv", index=False)
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=cases, required=True)
    parser.add_argument("--data", type=Path, default=root/"data")
    parser.add_argument("--graphs", type=Path, default=root/"_graphs_calibration")
    parser.add_argument("--graphs-only", action="store_true")
    parser.add_argument("--out", type=Path, default=root/"calibration_results")
    parser.add_argument("--cal-size", type=int, help="Override the case-specific number of calibration rows")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--h", type=int, default=20)
    parser.add_argument("--start", type=int, default=80, help="Number of initial test observations to exclude (zero-based evaluation start)")
    parser.add_argument("--include-mdl", action=argparse.BooleanOptionalAction, default=True,
                        help="Include MDL alongside KL by default. Use --no-include-mdl for KL only.")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.start) < 1 or args.h < 2:
        parser.error("Require positive epochs and start, and h >= 2")
    if args.check:
        load(args)
    elif args.graphs_only:
        with tempfile.TemporaryDirectory() as temp:
            run(args, Path(temp))
    else:
        setting = f"cal{args.cal_size}_max_h{args.h}_skip{args.start}_epochs{args.epochs}"
        destination = args.out / args.case / setting / ("kl_mdl" if args.include_mdl else "kl") / f"seed{args.seed}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            parser.error(f"Output exists: {destination}. Choose another --out.")
        with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
            run(args, Path(folder))
            Path(folder).rename(destination)
        print("Saved", destination)
