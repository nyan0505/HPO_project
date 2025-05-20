from ConfigSpace import ConfigurationSpace
from ConfigSpace.hyperparameters import (
    Hyperparameter,
    Constant,
    CategoricalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)
from hpo_algorithm import HPOAlgorithm

import numpy as np

class SuccessiveHalving(HPOAlgorithm):
    def __init__(self, configspace: ConfigurationSpace, fidelity_param: str, metric: str):
        """
        Initialize the Successive Halving (SH) algorithm.

        Args:
            configspace (ConfigurationSpace): Search space for hyperparameter configurations.
            fidelity_param (str): Name of the fidelity parameter (e.g., 'epoch', 'trainsize').
            metric (str): Performance metric to optimize (e.g., 'accuracy', 'loss').
        """
        self.configspace = configspace
        self.fidelity_param = fidelity_param
        self.metric = metric

        # Default halving rate η
        self.eta = 2

        # Adjust min/max budget and eta based on the fidelity parameter
        if fidelity_param == "epoch":
            self.min_budget, self.max_budget = 1, 81  # Suitable for nb301-like tasks
            self.eta = 2  # Standard halving rate

        elif fidelity_param == "trainsize":
            # Use finer-grained fidelity settings for datasets like xgboost
            self.min_budget, self.max_budget = 0.05, 1.0
            self.eta = 1.5  # Smaller halving rate → more rungs

        # Dictionary of hyperparameters for quick access
        self.hp_dict = {hp.name: hp for hp in self.configspace.get_hyperparameters()}

        # Sample an initial pool of 64 random configurations
        self.configs = [self._sample_random_config() for _ in range(64)]

        # Current depth level (rung) in SH
        self.rung = 0

        # Compute the max rung possible given budget range and η
        self.max_rung = int(np.floor(np.log(self.max_budget / self.min_budget) / np.log(self.eta)))

        # Pointer to current configuration in the configs list
        self.current_index = 0

        # Store evaluation results: config → list of (budget, score)
        self.results = {}

    def ask(self) -> tuple[dict, float]:
        """
        Suggest the next configuration and budget to evaluate.

        Returns:
            config (dict): Configuration dictionary.
            budget (float): Corresponding fidelity budget for evaluation.
        """
        # If all rungs are complete or no configs left, stop asking
        if self.rung > self.max_rung or len(self.configs) == 0:
            return None, None

        # If all configs in current rung have been evaluated, do not proceed
        if self.current_index >= len(self.configs):
            return None, None

        config = self.configs[self.current_index]

        # Compute budget for the current rung (exponential increase)
        budget = self.min_budget * (self.eta ** self.rung)

        # Ensure budget matches the expected type/format
        if self.fidelity_param == "epoch":
            budget = int(budget)  # epochs must be integers
        else:
            budget = round(min(budget, self.max_budget), 3)  # clip float budgets to max

        return config, budget

    def tell(self, config, val, budget) -> None:
        """
        Record the result from evaluating a configuration.

        Args:
            config (dict): The configuration evaluated.
            val (float): Observed performance.
            budget (float): Budget used in evaluation.
        """
        # Use a tuple of sorted config items as a unique, hashable key
        key = tuple(sorted(config.items()))
        if key not in self.results:
            self.results[key] = []
        self.results[key].append((budget, val))

        # Move pointer to next config in the current rung
        self.current_index += 1

        # If all configs in this rung have been evaluated
        if self.current_index >= len(self.configs):
            self.rung += 1
            self.current_index = 0  # reset index for new configs

            # Budget used in the previous rung
            prev_budget = self.min_budget * (self.eta ** (self.rung - 1))
            prev_budget = int(prev_budget) if self.fidelity_param == "epoch" else round(prev_budget, 3)

            # Gather only those configurations evaluated at the previous budget
            configs_with_score = [
                (cfg, vals[-1][1]) for cfg, vals in self.results.items()
                if vals[-1][0] == prev_budget
            ]

            # If no configs were evaluated in previous rung (shouldn't happen normally)
            if not configs_with_score:
                self.configs = []
                return

            # Select the top-performing 1/η configurations to advance
            reverse = self.metric != "loss"  # higher-is-better unless optimizing loss
            sorted_configs = sorted(configs_with_score, key=lambda x: x[1], reverse=reverse)

            # Keep top configs for next rung; at least one survives
            # Keep top configs for next rung; at least one survives
            num_promoted = max(1, len(sorted_configs) // self.eta)
            num_promoted = int(num_promoted)  # Fix: ensure slice index is int
            self.configs = [dict(cfg) for cfg, _ in sorted_configs[:num_promoted]]


    def _sample_parameter_random(self, param: Hyperparameter) -> float | int | str:
        """
        Randomly sample a value for a single hyperparameter, accounting for log-scale.

        Args:
            param (Hyperparameter): Hyperparameter object.

        Returns:
            A random value sampled from the hyperparameter domain.
        """
        rng = np.random.default_rng()
        if isinstance(param, UniformFloatHyperparameter):
            # If log scale is specified, sample in log space
            return float(np.exp(rng.uniform(np.log(param.lower), np.log(param.upper)))) if param.log else float(rng.uniform(param.lower, param.upper))
        elif isinstance(param, UniformIntegerHyperparameter):
            # Integer values must be rounded and clipped to bounds
            return int(np.clip(np.rint(np.exp(rng.uniform(np.log(param.lower), np.log(param.upper)))), param.lower, param.upper)) if param.log else int(rng.integers(param.lower, param.upper + 1))
        elif isinstance(param, CategoricalHyperparameter):
            return str(rng.choice(param.choices))
        elif isinstance(param, Constant):
            return param.value
        else:
            raise NotImplementedError(type(param))

    def _sample_random_config(self) -> dict:
        """
        Generate a random configuration by sampling all unconditional and valid conditional parameters.

        Returns:
            config_dict (dict): Fully specified configuration.
        """
        config_dict = {}

        # Sample all unconditional hyperparameters
        for name in self.configspace.get_all_unconditional_hyperparameters():
            config_dict[name] = self._sample_parameter_random(self.hp_dict[name])

        # Sample conditional hyperparameters only if conditions are satisfied
        for name in self.configspace.get_all_conditional_hyperparameters():
            hp = self.hp_dict[name]
            conditions = self.configspace.get_parent_conditions_of(hp)

            # Only include this conditional parameter if all parent conditions are satisfied
            if all(cond.evaluate(config_dict) for cond in conditions):
                config_dict[name] = self._sample_parameter_random(hp)

        return config_dict
