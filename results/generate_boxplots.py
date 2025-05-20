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

# use the script's own directory as root
script_dir = Path(__file__).resolve().parent
results_dir = script_dir

HPValue: TypeAlias = str | float | int
ConfigDict: TypeAlias = dict[str, HPValue]
DataObject: TypeAlias = tuple[ConfigDict, float]

pkl_paths = list(results_dir.glob("*.pkl"))
total_iters = len(pkl_paths)


def main() -> None:
    for iteration, pkl_path in enumerate(pkl_paths, start=1):
        # prepare output path and skip if it already exists
        out_png = results_dir / f"Boxplot_{pkl_path.stem}.png"
        if out_png.exists():
            print(
                f"{iteration}/{total_iters} "
                f"({iteration/total_iters:.2%}) - Skipping {pkl_path.name},"
                f" output {out_png.name} already exists."
            )
            continue

        with pkl_path.open("rb") as fh:
            data: list[DataObject] = pickle.load(fh)

        print(
            f"{iteration}/{total_iters} " f"({iteration/total_iters:.2%}) - {pkl_path}"
        )
        t0 = time.perf_counter()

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
            ohe = OneHotEncoder(
                handle_unknown="ignore", sparse_output=True
            )  # sklearn ≥1.2
        except TypeError:  # sklearn <1.2
            ohe = OneHotEncoder(handle_unknown="ignore", sparse=True)

        cat_pipe: Pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                ("encoder", ohe),
            ]
        )

        num_pipe: Pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )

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

        encoded_X = fitted_preproc.transform(X)
        if sparse.issparse(encoded_X):
            encoded_X = encoded_X.toarray()

        res = permutation_importance(
            rf,
            encoded_X,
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

        sorted_feats = (
            imp_feature.mean(axis=0).sort_values(ascending=False).index.tolist()
        )
        imp_feature = imp_feature[sorted_feats]

        fig, ax = plt.subplots(figsize=(20, 10))

        ax.boxplot(
            [imp_feature[col].values for col in sorted_feats],
            vert=False,
            tick_labels=sorted_feats,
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

        t1 = time.perf_counter()
        print(
            f"Wrote {out_png.relative_to(script_dir.parent)}, " f"took {t1 - t0:.2f} s."
        )


if __name__ == "__main__":
    main()
