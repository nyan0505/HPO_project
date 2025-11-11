import os
import numpy as np
import pandas as pd

from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.spea2 import SPEA2
from pymoo.termination import get_termination
from pymoo.optimize import minimize

from ConfigSpace import Configuration

from util import _clip_vector, _evaluate_vector


# Define the multi-objective problem using hyperparameter configurations
class ConfigOptimizationProblem(ElementwiseProblem):
    def __init__(self, cs, df, target_name):
        self.cs = cs  # ConfigurationSpace object
        self.df = df  # Dataset
        self.target_name = target_name  # Target column name
        self.hyperparameters = [hp.name for hp in cs.get_hyperparameters()]
        self.dim = len(self.hyperparameters)  # Number of dimensions = number of hyperparameters

        # Problem: 2 objectives (accuracy, runtime), no constraints
        super().__init__(n_var=self.dim, n_obj=2, n_constr=0,
                         xl=np.zeros(self.dim), xu=np.ones(self.dim))  # Normalized bounds [0,1]

    def _evaluate(self, x, out):
        # Ensure x is clipped to within [0,1]
        x_fixed = _clip_vector(x, self.cs)

        # Evaluate configuration (convert vector to actual config)
        config = Configuration(self.cs, vector=x_fixed, allow_inactive_with_values=True)
        result = _evaluate_vector(x_fixed, self.cs, self.df, self.target_name)

        acc = result[0]
        runtime = result[1]

        # Minimize: -accuracy (maximize accuracy), runtime
        out["F"] = [-float(acc), float(runtime)]


# Generic runner for any multi-objective algorithm
def run_multiobjective_algorithm(df, cs, pop_size, n_gen, target_name, algorithm_cls, algorithm_name, n_run=5):
    os.makedirs("results", exist_ok=True)  # Create results directory if needed
    all_runs = []

    for run_id in range(n_run):
        print(f"\n=== Run {run_id+1}/{n_run} ({algorithm_name}) ===")
        problem = ConfigOptimizationProblem(cs, df, target_name)

        # If algorithm is MOEA/D, initialize with reference directions
        if algorithm_name.upper() == "MOEAD":
            from pymoo.util.ref_dirs import get_reference_directions
            ref_dirs = get_reference_directions("uniform", n_dim=2, n_partitions=pop_size // 2)
            algorithm = algorithm_cls(ref_dirs=ref_dirs)
        else:
            algorithm = algorithm_cls(pop_size=pop_size)

        termination = get_termination("n_gen", n_gen)

        # Run optimization
        res = minimize(problem, algorithm, termination, seed=run_id, verbose=True)

        # Collect results from the final population
        results = []
        for ind in res.pop:
            x_fixed = _clip_vector(ind.X, cs)
            config = Configuration(cs, vector=x_fixed, allow_inactive_with_values=True)
            config_values = config.get_dictionary()

            result = _evaluate_vector(x_fixed, cs, df, target_name)
            acc = result[0]
            runtime = result[1]

            results.append({
                "config": config_values,
                "accuracy": round(acc, 2),
                "runtime": round(runtime, 2)
            })

        # Save run results to CSV
        df_result = pd.DataFrame(results)
        file_name = f"results/{algorithm_name.lower()}_run{run_id+1}.csv"
        df_result.to_csv(file_name, index=False)
        print(f"✅ {algorithm_name} Run {run_id+1} saved to {file_name}")
        all_runs.append(df_result)

    return all_runs


# Wrapper for NSGA-II
def run_multiple_nsga2(df, cs, pop_size, n_gen, target_name, n_runs=5):
    return run_multiobjective_algorithm(df, cs, pop_size, n_gen, target_name, NSGA2, "NSGA2", n_run=n_runs)


# Wrapper for SPEA2
def run_multiple_spea2(df, cs, pop_size, n_gen, target_name, n_runs=5):
    return run_multiobjective_algorithm(df, cs, pop_size, n_gen, target_name, SPEA2, "SPEA2", n_run=n_runs)


# Wrapper for MOEA/D
def run_multiple_moead(df, cs, pop_size, n_gen, target_name, n_runs=5):
    return run_multiobjective_algorithm(df, cs, pop_size, n_gen, target_name, MOEAD, "MOEAD", n_run=n_runs)
