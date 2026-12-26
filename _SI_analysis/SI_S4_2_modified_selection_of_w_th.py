"""
Compare two criteria for selecting the window size w and threshold TH.
This python script is intended to analyze SI Section S4.2.

For each w and its previously selected TH, let L_w be the sum of distances
from the training graphs to the medoid. The baseline divides L_w by w.
The alternative maximizes the mean distance to the medoid, L_w / I, where
I is the number of training graphs for that window size (graph_count).

This script plots both criteria against mean graph sparsity and saves the
values and plots in medoid_distance_comparison/. Final parameter selection
and anomaly detection performance evaluation are separate steps.

Run `python SI_S4_2_modified_selection_of_w_th.py` from this directory.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent / "1.3_sparsity_results"
CASES = {"generator": "Generator", "gearbox": "Gearbox",
         "trans2017": "Transformer (6 months)", "transformer": "Transformer (18 months)"}


def read_case(case):
    folder = ROOT / case / "sparsity_results"
    means = pd.read_csv(folder / "mean_sparsity.csv")
    losses = pd.read_csv(folder / "sparsity_vs_kmedoids_loss.csv")
    data = means.merge(losses, on=["window_size", "threshold"], validate="one_to_one",
                       suffixes=("", "_loss")).sort_values("window_size")
    if (data.window_size.tolist() != list(range(24, 97))
            or not np.allclose(data.mean_sparsity, data.mean_sparsity_loss)
            or not data.graph_count.gt(0).all() or not np.isfinite(data.kmedoids_loss).all()):
        raise ValueError(f"Check counts, windows and matching scores for {case}")
    data = data[["window_size", "threshold", "mean_sparsity", "graph_count", "kmedoids_loss"]].copy()
    data.insert(0, "case", case)
    data["loss_per_window_size"] = data.kmedoids_loss / data.window_size
    data["mean_medoid_distance"] = data.kmedoids_loss / data.graph_count
    return data


def main():
    fig, axes = plt.subplots(4, 2, figsize=(11, 12), sharex=True, sharey="col", layout="constrained")
    frames = []
    for row, (case, title) in zip(axes, CASES.items()):
        data = read_case(case)
        frames.append(data)
        for ax, metric in zip(row, ["loss_per_window_size", "mean_medoid_distance"]):
            dots = ax.scatter(data.mean_sparsity, data[metric], c=data.window_size,
                              cmap="viridis", vmin=24, vmax=96, s=28, edgecolors="white", linewidths=.4)
            ax.grid(alpha=.2)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(.5, 1)
            ax.set_ylim(bottom=0)
        row[0].set_ylabel(title)
    axes[0, 0].set_title(r"Loss divided by window size  $L_w / w$")
    axes[0, 1].set_title(r"Mean distance to medoid  $L_w / N_w$")
    fig.supxlabel("Mean graph sparsity")
    fig.colorbar(dots, ax=axes, label="Window size", ticks=range(24, 97, 12), shrink=.65)
    out = ROOT / "medoid_distance_comparison"
    out.mkdir(exist_ok=True)
    pd.concat(frames).to_csv(out / "comparison.csv", index=False)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"comparison.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
