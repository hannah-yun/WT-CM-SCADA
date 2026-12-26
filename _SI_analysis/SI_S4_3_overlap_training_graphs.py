"""
Generate graphs to study how overlapping training windows affect anomaly detection.
This is intended to analyze SI Section S4.3.

Here, the training window advances by one observation at a time, 
so consecutive windows of size w share w - 1 observations. 
Test windows retain the baseline stride of one.

Build graphs separately for each split using the training mean and standard
deviation. Save the graphs and window indices in _graphs_overlap/ by default
for subsequent evaluation. Window indices are zero-based and end-exclusive.

Run `python SI_S4_3_overlap_training_graphs.py --case gearbox` from this directory.
Omit --case to generate graphs for all four cases.
"""
import argparse
import importlib
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

builder = importlib.import_module("1_save_cosine_graphs_with_sigmoid")
ROOT = Path(__file__).resolve().parent
CASES = {
    "generator": ("T06", "generator_30var", 26, 0.87),
    "gearbox": ("T01", "gearbox_30var", 24, 0.875),
    "trans2017": ("T01", "transformer_30var_2017", 25, 0.87),
    "transformer": ("T01", "transformer_30var", 27, 0.84),
}


def generate(case, data_dir, output):
    turbine, suffix, width, threshold = CASES[case]
    destination = output / f"{case}_t{threshold:g}"
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Choose another --out directory.")
    with tempfile.TemporaryDirectory(dir=output) as temp:
        for split in ("train", "test"):
            path = data_dir / f"{turbine}_{split}_{suffix}.csv"
            frame = pd.read_csv(path).drop(columns=["Timestamp_clean", "health"], errors="ignore")
            if split == "train":
                columns = list(frame.columns)
            if len(columns) != 30 or set(frame.columns) != set(columns):
                raise ValueError(f"Expected matching 30 SCADA variables in {path}")
            values = frame[columns].to_numpy(dtype=float)
            if not np.isfinite(values).all() or len(values) < width:
                raise ValueError(f"Invalid or insufficient observations in {path}")
            if split == "train":
                mean, std = builder.fit_standardizer(values)
                with (Path(temp) / "standardize_stats.pkl").open("wb") as stream:
                    pickle.dump({"mean": mean, "std": std}, stream)
            standardized = builder.apply_standardizer(values, mean, std)
            graphs, windows = builder.build_window_graphs(
                standardized, window_size=width, step_size=1,
                method="cosine_row", threshold=threshold, weighted=False,
            )
            if len(graphs) != len(values) - width + 1 or len(windows) != len(graphs):
                raise ValueError(f"Unexpected graph count for {path}")
            if any(bounds != (i, i + width) for i, bounds in enumerate(windows)):
                raise ValueError(f"Unexpected window alignment for {path}")
            builder.save_split(temp, split, graphs, windows, columns)
            del graphs
        Path(temp).rename(destination)
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "_graphs_overlap")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.case:
        generate(name, args.data, args.out)
