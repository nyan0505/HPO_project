from build_configspace import build_lean_configspace
from sms_emoa import run_multiple_sms_emoa
from sms_with_kriging import run_multiple_sms_emoa_with_kriging

import os
import warnings
import pandas as pd
import openturns as ot

import openml


def _summarize_runs(
    algorithm: str,
    runs: list[pd.DataFrame],
    lambda_value: int | None = None,
    omega_value: float | None = None,
) -> pd.DataFrame:
    rows = []
    for idx, run_df in enumerate(runs, start=1):
        rows.append(
            {
                "algorithm": algorithm,
                "run": idx,
                "lambda": lambda_value,
                "omega": omega_value,
                "best_accuracy": float(run_df["accuracy"].max()),
                "mean_accuracy": float(run_df["accuracy"].mean()),
                "mean_runtime": float(run_df["runtime"].mean()),
            }
        )
    return pd.DataFrame(rows)

def main():
    warnings.filterwarnings("ignore")
    ot.Log.Show(ot.Log.NONE)

    print("=== Preparing dataset ===")
    dataset = openml.datasets.get_dataset(1471)
    df, _, _, _ = dataset.get_data()
    target_name = dataset.default_target_attribute
    data_frac = float(os.getenv("DATA_FRAC", "0.2"))
    df = df.sample(frac=data_frac, random_state=42)
    cs = build_lean_configspace()
    pop_size = int(os.getenv("POP_SIZE", "30"))
    n_gen = int(os.getenv("N_GEN", "300"))
    n_runs = int(os.getenv("N_RUNS", "3"))
    lambda_grid = [10, 20, 30]
    omega_grid = [1.0, 1.96, 2.5]

    os.makedirs("results", exist_ok=True)

    print("=== Running SMS-EMOA (without Kriging) ===")
    base_runs = run_multiple_sms_emoa(df, cs, pop_size, n_gen, target_name, n_runs=n_runs)

    summary_parts = [_summarize_runs("sms_emoa", base_runs)]

    for lambda_value in lambda_grid:
        print(f"=== Running SMS-EMOA + Kriging (MEAN, lambda={lambda_value}) ===")
        mean_runs = run_multiple_sms_emoa_with_kriging(
            df,
            cs,
            pop_size,
            n_gen,
            target_name,
            mode="mean",
            n_runs=n_runs,
            lambda_=lambda_value,
            file_tag=f"lam{lambda_value}",
        )
        summary_parts.append(
            _summarize_runs(
                "sms_emoa_kriging_mean",
                mean_runs,
                lambda_value=lambda_value,
            )
        )

    for lambda_value in lambda_grid:
        for omega_value in omega_grid:
            print(
                f"=== Running SMS-EMOA + Kriging (LB, lambda={lambda_value}, omega={omega_value}) ==="
            )
            lb_runs = run_multiple_sms_emoa_with_kriging(
                df,
                cs,
                pop_size,
                n_gen,
                target_name,
                mode="lb",
                n_runs=n_runs,
                lambda_=lambda_value,
                omega=omega_value,
                file_tag=f"lam{lambda_value}_om{str(omega_value).replace('.', 'p')}",
            )
            summary_parts.append(
                _summarize_runs(
                    "sms_emoa_kriging_lb",
                    lb_runs,
                    lambda_value=lambda_value,
                    omega_value=omega_value,
                )
            )

    summary_df = pd.concat(summary_parts, ignore_index=True)
    summary_path = "results/sms_emoa_comparison_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"=== Comparison summary saved: {summary_path} ===")

if __name__ == "__main__":
    main()
