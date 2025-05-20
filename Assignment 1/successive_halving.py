from ConfigSpace import ConfigurationSpace
from ConfigSpace.hyperparameters import Hyperparameter, Constant
from hpo_algorithm import HPOAlgorithm

import numpy as np
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

class SuccessiveHalving(HPOAlgorithm):
    def __init__(self, configspace: ConfigurationSpace, fidelity_param: str, metric: str):
        """
        Initialize the Successive Halving (SH) algorithm.

        Args:
            configspace (ConfigurationSpace): The search space for hyperparameter configurations.
            fidelity_param (str): The name of the fidelity parameter (e.g., 'epoch' or 'trainsize').
            metric (str): The performance metric to optimize (e.g., 'accuracy' or 'loss').
        """
        self.configspace = configspace
        self.fidelity_param = fidelity_param
        self.metric = metric

        self.eta = 2  # Halving rate: only the top 1/eta configurations survive each round

        # Set fidelity budget range depending on the fidelity type
        if fidelity_param == "epoch":
            self.min_budget, self.max_budget = 1, 81
        elif fidelity_param == "trainsize":
            self.min_budget, self.max_budget = 0.3, 1.0

        self.hp_dict = {hp.name: hp for hp in self.configspace.get_hyperparameters()}

        # Initial set of random configurations (uniformly sampled)
        self.configs = [self._sample_random_config() for _ in range(64)]

        self.rung = 0  # Current "round" of SH
        self.max_rung = int(np.floor(np.log(self.max_budget / self.min_budget) / np.log(self.eta)))
        self.current_index = 0  # Pointer to current config being evaluated in this rung

        # Dictionary to store results: config (as tuple) -> list of (budget, score)
        self.results = {}

    def ask(self) -> tuple[dict, float]:
        """
        Return the next configuration and budget to evaluate.

        Returns:
            tuple:
                config (dict): Suggested configuration.
                budget (float): Fidelity budget to use for evaluation.
        """
        if self.rung > self.max_rung or len(self.configs) == 0:
            return None, None

        if self.current_index >= len(self.configs):
            return None, None

        config = self.configs[self.current_index]

        # Compute budget for the current rung
        budget = self.min_budget * (self.eta ** self.rung)
        if self.fidelity_param == "epoch":
            budget = int(budget)
        else:
            budget = round(min(budget, self.max_budget), 3)

        return config, budget

    def tell(self, config, val, budget) -> None:
        """
        Record the result of evaluating a configuration at a given budget.

        Args:
            config (dict): The configuration evaluated.
            val (float): The observed performance value.
            budget (float): The budget used in this evaluation.
        """
        key = tuple(sorted(config.items()))  # Use a tuple of sorted items as a hashable key
        if key not in self.results:
            self.results[key] = []
        self.results[key].append((budget, val))

        self.current_index += 1  # Move to the next configuration in current rung

        # If current rung is complete, promote the top configurations
        if self.current_index >= len(self.configs):
            self.rung += 1
            self.current_index = 0

            # Determine budget of the previous rung
            prev_budget = self.min_budget * (self.eta ** (self.rung - 1))
            prev_budget = int(prev_budget) if self.fidelity_param == "epoch" else round(prev_budget, 3)

            # Filter results that were evaluated with the previous budget
            configs_with_score = [
                (cfg, vals[-1][1]) for cfg, vals in self.results.items()
                if vals[-1][0] == prev_budget
            ]

            if not configs_with_score:
                self.configs = []
                return

            # Select top 1/eta configurations for the next rung
            sorted_configs = sorted(configs_with_score, key=lambda x: x[1], reverse=True)
            self.configs = [dict(cfg) for cfg, _ in sorted_configs[:max(1, len(sorted_configs) // self.eta)]]

    def _sample_parameter_random(self, param: Hyperparameter) -> float | int | str:
        """
        Randomly sample a value for a single hyperparameter.

        Args:
            param (Hyperparameter): The hyperparameter to sample from.

        Returns:
            A sampled value: float, int, or str depending on the hyperparameter type.
        """
        rng = np.random.default_rng()
        if isinstance(param, UniformFloatHyperparameter):
            return float(np.exp(rng.uniform(np.log(param.lower), np.log(param.upper)))) if param.log else float(rng.uniform(param.lower, param.upper))
        elif isinstance(param, UniformIntegerHyperparameter):
            return int(np.clip(np.rint(np.exp(rng.uniform(np.log(param.lower), np.log(param.upper)))), param.lower, param.upper)) if param.log else int(rng.integers(param.lower, param.upper + 1))
        elif isinstance(param, CategoricalHyperparameter):
            return str(rng.choice(param.choices))
        elif isinstance(param, Constant):
            return param.value
        else:
            raise NotImplementedError(type(param))

    def _sample_random_config(self) -> dict:
        """
        Sample a valid random configuration, handling conditional hyperparameters properly.

        Returns:
            dict: A fully-specified configuration dictionary.
        """
        config_dict = {}

        # Sample unconditional hyperparameters
        for name in self.configspace.get_all_unconditional_hyperparameters():
            config_dict[name] = self._sample_parameter_random(self.hp_dict[name])

        # Sample conditional hyperparameters only if their conditions are satisfied
        for name in self.configspace.get_all_conditional_hyperparameters():
            hp = self.hp_dict[name]
            conditions = self.configspace.get_parent_conditions_of(hp)
            if all(cond.evaluate(config_dict) for cond in conditions):
                config_dict[name] = self._sample_parameter_random(hp)

        return config_dict
