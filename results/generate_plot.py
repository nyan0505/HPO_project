#!/usr/bin/env python3
"""generate_plot.py"""

import pickle
import time
from pathlib import Path
from typing import TypeAlias

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

script_dir = Path(__file__).resolve().parent
results_dir = script_dir

HPValue: TypeAlias = str | float | int
ConfigDict: TypeAlias = dict[str, HPValue]
DataObject: TypeAlias = tuple[ConfigDict, float]

pkl_paths = list(results_dir.glob("*.pkl"))
total_iters = len(pkl_paths)


def _run_iteration_sorted(data: list[DataObject]) -> None:
    accs = sorted([acc for _, acc in data])
    plt.plot(range(len(accs)), accs)


def _run_iteration_normal(data: list[DataObject]) -> None:
    accs = [acc for _, acc in data]
    plt.plot(range(len(accs)), accs)


def run_iteration(iteration: int, pkl_path: Path) -> None:
    """Processes the file pointing to pkl_path."""
    # prepare output path and skip if it already exists
    out_png = results_dir / f"Plot_{pkl_path.stem}.png"
    if out_png.exists():
        print(
            f"{iteration}/{total_iters} "
            f"({iteration/total_iters:.2%}) - Skipping {pkl_path.name},"
            f" output {out_png.name} already exists."
        )
        return

    with pkl_path.open("rb") as fh:
        data: list[DataObject] = pickle.load(fh)

    print(f"{iteration}/{total_iters} " f"({iteration/total_iters:.2%}) - {pkl_path}")
    t0 = time.perf_counter()

    fig, ax = plt.subplots(figsize=(20, 10))
    if "RandomSearch" in pkl_path.name:
        _run_iteration_sorted(data)
    else:
        _run_iteration_normal(data)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Accuracy per Iteration Plot\n{pkl_path.stem}")
    plt.tight_layout()

    plt.savefig(out_png, dpi=300)
    plt.close(fig)

    t1 = time.perf_counter()
    print(f"Wrote {out_png.relative_to(script_dir.parent)}, " f"took {t1 - t0:.2f} s.")


def main() -> None:
    """Iterates through all the files in the current directory."""
    for iteration, pkl_path in enumerate(pkl_paths, start=1):
        try:
            run_iteration(iteration, pkl_path)
        except Exception as e:  # type: ignore
            print(f"Got excepction on iteration {iteration} - {pkl_path}: {e}")


if __name__ == "__main__":
    main()
