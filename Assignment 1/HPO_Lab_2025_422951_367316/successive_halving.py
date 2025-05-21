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
        Initialize Successive Halving with a configuration space, fidelity parameter, and metric.
        """
        self.configspace = configspace
        self.fidelity_param = fidelity_param
        self.metric = metric

        # Set minimum and maximum budgets depending on fidelity type
        if fidelity_param == "epoch":
            # For epoch-based training (e.g., neural networks)
            self.min_budget, self.max_budget = 1, 81
            self.eta = 2  # Standard SH value

        elif fidelity_param == "trainsize":
            # For data subset-based training (e.g., partial dataset training)
            self.min_budget, self.max_budget = 0.1, 1.0
            self.eta = 1.5  # Less aggressive since data scaling is subtler

        # Dictionary to quickly access hyperparameters by name
        self.hp_dict = {hp.name: hp for hp in self.configspace.get_hyperparameters()}

        # Sample an initial large pool of random configurations
        self.configs = [self._sample_random_config() for _ in range(256)]

        # Track which "rung" (iteration level) of SH we are in
        self.rung = 0

        # Maximum number of SH rungs based on budget progression
        self.max_rung = int(np.floor(np.log(self.max_budget / self.min_budget) / np.log(self.eta)))

        # Index to track which configuration in the current rung is being evaluated
        self.current_index = 0

        # Store evaluation results: {config (as key): [(budget, performance)]}
        self.results = {}

    def ask(self) -> tuple[dict, float]:
        """
        Return the next configuration and budget to evaluate.
        If the current rung is finished or no configs left, return None.
        """
        if self.rung > self.max_rung or len(self.configs) == 0:
            return None, None

        if self.current_index >= len(self.configs):
            return None, None

        config = self.configs[self.current_index]

        # Compute budget for this rung
        budget = self.min_budget * (self.eta ** self.rung)
        budget = int(budget) if self.fidelity_param == "epoch" else round(min(budget, self.max_budget), 3)

        # Inject fidelity value into config dictionary
        config_with_fidelity = dict(config)
        config_with_fidelity[self.fidelity_param] = budget
        return config_with_fidelity, budget

    def tell(self, config, val, budget) -> None:
        """
        Report the result of evaluating a configuration at a specific budget.
        Store the result and prepare for the next rung if needed.
        """
        # Remove fidelity from the config key for fair comparison
        config_cleaned = {k: v for k, v in config.items() if k != self.fidelity_param}
        key = tuple(sorted(config_cleaned.items()))

        # Add performance result
        if key not in self.results:
            self.results[key] = []
        self.results[key].append((budget, val))

        # Move to next configuration
        self.current_index += 1

        # If we evaluated all configs in current rung, prepare the next rung
        if self.current_index >= len(self.configs):
            self.rung += 1
            self.current_index = 0

            # Determine the previous rung’s budget (used for selecting top performers)
            prev_budget = self.min_budget * (self.eta ** (self.rung - 1))
            prev_budget = int(prev_budget) if self.fidelity_param == "epoch" else round(prev_budget, 3)

            # Filter configs that have been evaluated at the current rung’s budget
            configs_with_score = [
                (cfg, vals[-1][1]) for cfg, vals in self.results.items()
                if vals[-1][0] == prev_budget
            ]

            if not configs_with_score:
                self.configs = []  # No configs to promote
                return

            # Rank configs by score
            sorted_configs = sorted(configs_with_score, key=lambda x: x[1], reverse=True)

            # Retain top 1/eta performers
            num_promoted = max(1, len(sorted_configs) // self.eta)
            num_promoted = int(num_promoted)

            # Restore configs to dict format for reuse in next rung
            self.configs = [dict(cfg) for cfg, _ in sorted_configs[:num_promoted]]

    def _sample_parameter_random(self, param: Hyperparameter) -> float | int | str:
        """
        Randomly sample a value for a single hyperparameter, respecting log-scale if specified.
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
        Sample a full configuration from the config space.
        Handles both unconditional and conditional parameters.
        """
        config_dict = {}

        # Sample unconditional hyperparameters first
        for name in self.configspace.get_all_unconditional_hyperparameters():
            config_dict[name] = self._sample_parameter_random(self.hp_dict[name])

        # Sample conditional hyperparameters if conditions are met
        for name in self.configspace.get_all_conditional_hyperparameters():
            hp = self.hp_dict[name]
            conditions = self.configspace.get_parent_conditions_of(hp)
            if all(cond.evaluate(config_dict) for cond in conditions):
                config_dict[name] = self._sample_parameter_random(hp)

        return config_dict
