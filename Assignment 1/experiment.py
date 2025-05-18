from random_search import RandomSearch
from bayesian_optimisation import BayesianOptimisation
from grid_search import GridSearch
from successive_halving import SuccessiveHalving
from yahpo_gym.local_config import LocalConfiguration

from yahpo_gym import BenchmarkSet
import pickle



def run(optimiser_class, scenario, instance, fidelity_param, total_budget, metric):
    """
    Run the specified optimiser on the given benchmark.
from random_search import RandomSearch
from bayesian_optimisation import BayesianOptimisation
from grid_search import GridSearch
from successive_halving import SuccessiveHalving
from yahpo_gym.local_config import LocalConfiguration

from yahpo_gym import BenchmarkSet
import pickle



def run(optimiser_class, scenario, instance, fidelity_param, total_budget, metric):
    """
    Run the specified optimiser on the given benchmark.

    Parameters:
    optimiser (str): The name of the optimiser to use.
    benchmark (str): The name of the benchmark to use.
    """
    bench = BenchmarkSet(scenario)
    bench.set_instance(instance)
    configspace = bench._get_config_space()

    optimiser = optimiser_class(configspace, fidelity_param, metric)

    runs = []
    # Run the optimiser on the benchmark
    cur_budget = 0
    num = 1
    while cur_budget < total_budget:
        # Get the next configuration to evaluate

        config, budget = optimiser.ask()
        print(budget)
        # Evaluate the configuration on the benchmark
        #budget is fidelity_param
        #result is a value of metric 
        if(config is None):
            break
        result_dict = bench.objective_function(config)
        result = result_dict[0][metric]

        # Update the optimiser with the result
        optimiser.tell(config, result, budget)
        # Increment the budget
        cur_budget += budget
        runs.append((config, result))
        

    with open(
        f"results/{optimiser_class.__name__}_{scenario}_{instance}.pkl", "wb"
    ) as f:
        pickle.dump(runs, f)


if __name__ == "__main__":
    total_budget = 500

    for scenario, instance, fidelity_param, metric in [
        ("nb301", "cifar10", "epoch", "val_accuracy"),
        ("rbv2_xgboost", "16", "trainsize", "acc"),
    ]:
        for optimiser_class in [
            # RandomSearch,
            # BayesianOptimisation,
            # GridSearch,
            SuccessiveHalving
        ]:
            print(
                f"Running {optimiser_class.__name__} on {scenario} {instance} with {fidelity_param}"
            )
            run(optimiser_class, scenario, instance, fidelity_param, total_budget, metric)
            print("done")

    Parameters:
    optimiser (str): The name of the optimiser to use.
    benchmark (str): The name of the benchmark to use.
    """
    bench = BenchmarkSet(scenario)
    bench.set_instance(instance)
    configspace = bench._get_config_space()

    optimiser = optimiser_class(configspace, fidelity_param, metric)

    runs = []
    # Run the optimiser on the benchmark
    cur_budget = 0
    num = 1
    while cur_budget < total_budget:
        # Get the next configuration to evaluate

        config, budget = optimiser.ask()

        # Evaluate the configuration on the benchmark
        #budget is fidelity_param
        #result is a value of metric 

        result_dict = bench.objective_function(config)
        result = result_dict[0][metric]

        # Update the optimiser with the result
        optimiser.tell(config, result, budget)
        # Increment the budget
        cur_budget += budget
        runs.append((config, result))
        

    with open(
        f"results/{optimiser_class.__name__}_{scenario}_{instance}.pkl", "wb"
    ) as f:
        pickle.dump(runs, f)


if __name__ == "__main__":
    total_budget = 500

    for scenario, instance, fidelity_param, metric in [
        ("nb301", "cifar10", "epoch", "val_accuracy"),
        ("rbv2_xgboost", "16", "trainsize", "acc"),
    ]:
        for optimiser_class in [
            # RandomSearch,
            BayesianOptimisation
            # GridSearch,
            # SuccessiveHalving,
        ]:
            print(
                f"Running {optimiser_class.__name__} on {scenario} {instance} with {fidelity_param}"
            )
            run(optimiser_class, scenario, instance, fidelity_param, total_budget, metric)
            print("done")
