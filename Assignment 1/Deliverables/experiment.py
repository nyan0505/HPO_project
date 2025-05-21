"""experiment.py"""

import pickle
from pathlib import Path

from bayesian_optimisation import BayesianOptimisation
from grid_search import GridSearch
from random_search import RandomSearch
from successive_halving import SuccessiveHalving
from yahpo_gym import BenchmarkSet
from yahpo_gym.local_config import LocalConfiguration

results_fp = Path("results")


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
    # configspace = bench.get_opt_space(drop_fidelity_params=False)
    configspace = bench._get_config_space()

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
            print(f"\t{num:4}: {cur_budget:.1f} / {total_budget:.1f}")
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
        filename = f"{optimiser_class.__name__}_{scenario}_{instance}.pkl"

    with open(results_fp.joinpath(filename), "wb") as f:
        pickle.dump(runs, f)


def format_run_filename(
    optimiser_name: str, scenario: str, instance: str, run_id: int
) -> str:
    """Formats the run filename, incorporating the run id."""
    return f"{optimiser_name}_{scenario}_{instance}_{run_id}.pkl"


def main() -> None:
    """Runs the experiment for the two benchmarks and all four optimiser classes."""
    total_budget = 1000.0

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
            # Run the non-determinsitic optimisers 5 times for reproducibility.
            for run_id in range(5):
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
                # GridSearch is deterministic so we only need one run
                if optimiser_class.__name__ == "GridSearch":
                    break


if __name__ == "__main__":
    main()
