#!/usr/bin/env python3
"""generate_boxplots.py

Creates a full‐feature box-plot for every *.pkl in the working
directory.  If the permutation-importance result has more than
eight features, an additional “small” plot (top-8 features only)
is saved with the prefix ``Boxplot_Small_``.  Both images are
individually skipped when they already exist.
"""

from __future__ import annotations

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


PREFIX_TO_REMOVE = "NetworkSelectorDatasetInfo_COLON_darts_COLON_"


def run_iteration(iteration: int, pkl_path: Path) -> None:
    """Process a single pickle file and write one or two box-plots."""
    out_png = results_dir / f"Boxplot_{pkl_path.stem}.png"
    out_png_small = results_dir / f"Boxplot_Small_{pkl_path.stem}.png"

    # Fast-path skip: if both images already exist we can bail out early
    if out_png.exists() and out_png_small.exists():
        print(
            f"{iteration}/{total_iters} "
            f"({iteration/total_iters:.2%}) - Skipping {pkl_path.name}, "
            "both output files already exist."
        )
        return

    with pkl_path.open("rb") as fh:
        data: list[DataObject] = pickle.load(fh)

    print(f"{iteration}/{total_iters} ({iteration/total_iters:.2%}) - {pkl_path}")
    t0 = time.perf_counter()

    # ---------------------------------------------------------------------
    # Flatten data and build DataFrame
    flat: list[dict[str, HPValue]] = []
    for params, acc in data:
        rec = params.copy()
        rec["score"] = acc
        flat.append(rec)

    df = pd.DataFrame.from_records(flat)

    constant_cols = df.columns[df.nunique() <= 1]
    df = df.drop(columns=constant_cols)

    feature_cols = [c for c in df.columns if c != "score"]
    X, y = df[feature_cols], df["score"]

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)  # sklearn ≥1.2
    except TypeError:  # sklearn <1.2
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=True)

    cat_pipe: Pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encoder", ohe),
        ]
    )
    num_pipe: Pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])

    preproc = ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, cat_cols),
            ("num", num_pipe, num_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    pipe = make_pipeline(preproc, rf).fit(X, y)

    fitted_preproc = pipe.named_steps["columntransformer"]
    feature_names: list[str] = []

    if cat_cols:
        fitted_cat_pipe = fitted_preproc.named_transformers_["cat"]
        fitted_ohe = fitted_cat_pipe.named_steps["encoder"]
        feature_names.extend(fitted_ohe.get_feature_names_out(cat_cols))

    feature_names.extend(num_cols)
    feature_names = np.asarray(feature_names)

    encoded_x = fitted_preproc.transform(X)
    if sparse.issparse(encoded_x):
        encoded_x = encoded_x.toarray()

    res = permutation_importance(
        rf,
        encoded_x,
        y,
        n_repeats=30,
        random_state=42,
        n_jobs=-1,
    )

    imp_dummy = pd.DataFrame(res.importances.T, columns=feature_names)
    imp_feature = pd.DataFrame(
        {
            feat: imp_dummy[feat]
            if feat in imp_dummy.columns
            else imp_dummy.filter(like=f"{feat}_").sum(axis=1)
            for feat in feature_cols
        }
    )

    sorted_feats = imp_feature.mean(axis=0).sort_values(ascending=False).index.tolist()
    imp_feature = imp_feature[sorted_feats]

    # ------------------------------------------------------------------
    # Prepare labels with the specified prefix removed
    display_feats = [feat.removeprefix(PREFIX_TO_REMOVE) for feat in sorted_feats]

    if not out_png.exists():
        fig, ax = plt.subplots(figsize=(20, 10))
        ax.boxplot(
            [imp_feature[col].values for col in sorted_feats],
            vert=False,
            tick_labels=display_feats,
            patch_artist=True,
            boxprops={"facecolor": "white", "edgecolor": "black"},
            medianprops={"color": "black"},
            whiskerprops={"color": "black"},
            capprops={"color": "black"},
            flierprops={
                "marker": "o",
                "markerfacecolor": "none",
                "markeredgecolor": "black",
            },
        )
        ax.set_xlabel("Importance")
        ax.set_title(f"Importance Boxplot {pkl_path.stem}")
        plt.tight_layout()
        plt.savefig(out_png, dpi=300)
        plt.close(fig)
        print(f"Wrote {out_png.relative_to(script_dir.parent)}")

    if len(sorted_feats) > 8 and not out_png_small.exists():
        top8 = sorted_feats[:8]
        display_top8 = [feat.removeprefix(PREFIX_TO_REMOVE) for feat in top8]

        fig_s, ax_s = plt.subplots(figsize=(12, 6))
        ax_s.boxplot(
            [imp_feature[col].values for col in top8],
            vert=False,
            tick_labels=display_top8,
            patch_artist=True,
            boxprops={"facecolor": "white", "edgecolor": "black"},
            medianprops={"color": "black"},
            whiskerprops={"color": "black"},
            capprops={"color": "black"},
            flierprops={
                "marker": "o",
                "markerfacecolor": "none",
                "markeredgecolor": "black",
            },
        )
        ax_s.set_xlabel("Importance")
        ax_s.set_title(f"Importance Boxplot (Top-8) {pkl_path.stem}")
        plt.tight_layout()
        plt.savefig(out_png_small, dpi=300)
        plt.close(fig_s)
        print(f"Wrote {out_png_small.relative_to(script_dir.parent)}")

    t1 = time.perf_counter()
    print(f"Finished, took {t1 - t0:.2f} s.")


def main() -> None:
    """Iterate through all *.pkl files in the working directory."""
    for iteration, pkl_path in enumerate(pkl_paths, start=1):
        try:
            run_iteration(iteration, pkl_path)
        except Exception as e:  # noqa: BLE001
            print(f"Exception on iteration {iteration} - {pkl_path}: {e}")


if __name__ == "__main__":
    main()
