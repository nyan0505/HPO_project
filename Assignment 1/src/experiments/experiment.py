import csv
from pathlib import Path

from src.algorithms.bayesian_optimisation import BayesianOptimisation
from src.algorithms.grid_search import GridSearch
from src.algorithms.random_search import RandomSearch
from src.algorithms.successive_halving import SuccessiveHalving
from yahpo_gym import BenchmarkSet
from yahpo_gym.local_config import LocalConfiguration


results_fp = Path(__file__).resolve().parents[2] / "results"
data_fp = Path(__file__).resolve().parents[2] / "_data"

results_fp.mkdir(parents=True, exist_ok=True)


def configure_yahpo_data_path() -> None:
    """Configure YAHPO gym to use the local Assignment 1 _data directory."""
    local_cfg = LocalConfiguration()
    try:
        local_cfg.set_data_path(str(data_fp))
    except Exception:
        local_cfg.init_config(data_path=str(data_fp))

def run(
    optimiser_class,
    scenario: str,
    instance: str,
    fidelity_param: str,
    total_budget: float,
    metric: str,
    filename: str | None = None,
    run_id: int = 0,
) -> None:
    """
    Run the specified optimiser on the given benchmark.

    Parameters:
    optimiser (str): The name of the optimiser to use.
    benchmark (str): The name of the benchmark to use.
    """
    bench = BenchmarkSet(scenario)
    bench.set_instance(instance)
    
    # --- [수정된 부분] 전체 탐색 공간이 아닌, 해당 인스턴스에 최적화된 공간만 가져옵니다 ---
    configspace = bench.get_opt_space(drop_fidelity_params=False)
    # ---------------------------------------------------------------------------------

    optimiser = optimiser_class(configspace, fidelity_param, metric)
    optimiser.seed = run_id  # Makes the runs reproducable

    runs = []
    # Run the optimiser on the benchmark
    cur_budget = 0
    num = 1
    while cur_budget < total_budget:
        # Get the next configuration to evaluate

        config, budget = optimiser.ask()
        if num % 25 == 0:
            print(f"\t{num:4}: {cur_budget:4} / {total_budget}")
        # Evaluate the configuration on the benchmark
        # budget is fidelity_param
        # result is a value of metric
        if config is None:
            break
        result_dict = bench.objective_function(config)
        result = result_dict[0][metric]

        # Update the optimiser with the result
        optimiser.tell(config, result, budget)
        # Increment the budget
        cur_budget += budget
        runs.append((config, result))
        num += 1

    if filename is None:
        filename = f"{optimiser_class.__name__}_{scenario}_{instance}.csv"

    if runs:
        config_rows: list[dict] = []
        all_config_keys: set[str] = set()

        for config, _ in runs:
            if hasattr(config, "get_dictionary"):
                row = config.get_dictionary().copy()
            elif isinstance(config, dict):
                row = config.copy()
            else:
                row = {"config": str(config)}
            config_rows.append(row)
            all_config_keys.update(row.keys())

        fieldnames = sorted(all_config_keys) + [metric]

        with open(results_fp.joinpath(filename), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for row, (_, result) in zip(config_rows, runs):
                row[metric] = result
                writer.writerow(row)


def format_run_filename(
    optimiser_name: str, scenario: str, instance: str, run_id: int
) -> str:
    """Formats the run filename, incorporating the run id."""
    return f"{optimiser_name}_{scenario}_{instance}_{run_id}.csv"


def main() -> None:
    """Runs the experiment for the two benchmarks and all four optimiser classes."""
    configure_yahpo_data_path()

    total_budget = 100.0
    stochastic_runs = 3

    optimiser_classes = [
        RandomSearch,
        BayesianOptimisation,
        GridSearch,
        SuccessiveHalving,
    ]

    for scenario, instance, fidelity_param, metric in [
        ("nb301", "cifar10", "epoch", "val_accuracy"),
        ("rbv2_xgboost", "16", "trainsize", "acc"),
    ]:
        for optimiser_class in optimiser_classes:
            num_runs = 1 if optimiser_class is GridSearch else stochastic_runs
            for run_id in range(num_runs):
                print(
                    f"Executing {run_id+1}. run for {optimiser_class.__name__} on {scenario} {instance} with {fidelity_param}"
                )
                filename = format_run_filename(
                    optimiser_class.__name__, scenario, instance, run_id
                )
                run(
                    optimiser_class,
                    scenario,
                    instance,
                    fidelity_param,
                    total_budget,
                    metric,
                    filename=filename,
                    run_id=run_id,
                )
                print("done")


if __name__ == "__main__":
    main()