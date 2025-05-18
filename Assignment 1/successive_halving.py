from ConfigSpace import ConfigurationSpace
from hpo_algorithm import HPOAlgorithm
import numpy as np
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

class SuccessiveHalving(HPOAlgorithm):
    def __init__(self, configspace: ConfigurationSpace, fidelity_param: str, metric: str):
        self.configspace = configspace
        self.fidelity_param = fidelity_param
        self.metric = metric

        self.eta = 2  # reduction factor

        if fidelity_param == "epoch":
            self.min_budget, self.max_budget = 1, 81
        elif fidelity_param == "trainsize":
            self.min_budget, self.max_budget = 0.3, 1.0

        self.configs = self._generate_n_random_configs(64)
        self.rung = 0
        self.max_rung = int(np.floor(np.log(self.max_budget / self.min_budget) / np.log(self.eta)))
        self.current_index = 0
        self.results = {}

    def ask(self) -> tuple[dict, float]:
        if self.rung > self.max_rung or len(self.configs) == 0:
            return None, None

        if self.current_index >= len(self.configs):
            return None, None

        config = self.configs[self.current_index]
        budget = self.min_budget * (self.eta ** self.rung)
        if self.fidelity_param == "epoch":
            budget = int(budget)
        else:
            budget = round(min(budget, self.max_budget), 3)

        return config, budget

    def tell(self, config, val, budget) -> None:
        key = tuple(sorted(config.items()))
        if key not in self.results:
            self.results[key] = []
        self.results[key].append((budget, val))

        self.current_index += 1

        if self.current_index >= len(self.configs):
            self.rung += 1
            self.current_index = 0

            
            prev_budget = self.min_budget * (self.eta ** (self.rung - 1))
            prev_budget = int(prev_budget) if self.fidelity_param == "epoch" else round(prev_budget, 3)

            configs_with_score = [(cfg, vals[-1][1]) for cfg, vals in self.results.items() if vals[-1][0] == prev_budget]
            if not configs_with_score:
                self.configs = []
                return

            
            sorted_configs = sorted(configs_with_score, key=lambda x: x[1], reverse=True)
            self.configs = [dict(cfg) for cfg, _ in sorted_configs[:max(1, len(sorted_configs) // self.eta)]]

    def _manual_sample_config(self) -> dict:
        config = {}

        # Step 1: Sample all unconditional hyperparameters
        for hp in self.configspace.get_hyperparameters():
            name = hp.name
            conditions = self.configspace.get_conditions()
            cond_dict = {cond.child.name: cond for cond in conditions}

            if name not in cond_dict:
                config[name] = self._sample_single_hp(hp)

        # Step 2: Iteratively sample conditional hyperparameters
        max_iterations = 100  # safety limit to prevent infinite loop
        iteration = 0
        changed = True

        while changed and iteration < max_iterations:
            changed = False
            iteration += 1

            for hp in self.configspace.get_hyperparameters():
                name = hp.name
                if name in config:
                    continue

                # Get all conditions where this hyperparameter is a child
                conds = [cond for cond in self.configspace.get_conditions() if cond.child.name == name]

                # If no conditions or condition is satisfied, sample the hyperparameter
                if not conds or conds[0].evaluate(config):
                    config[name] = self._sample_single_hp(hp)
                    changed = True

        # Check if the loop exited due to hitting the iteration limit
        if iteration >= max_iterations:
            raise RuntimeError("Exceeded maximum iterations while resolving conditional hyperparameters. "
                               "Please check for circular or unsatisfiable conditions in the ConfigSpace.")

        return self._strip_inactive_hyperparameters(config)

    def _sample_single_hp(self, hp):
        if isinstance(hp, UniformFloatHyperparameter):
            return float(np.random.uniform(hp.lower, hp.upper))
        elif isinstance(hp, UniformIntegerHyperparameter):
            return int(np.random.randint(hp.lower, hp.upper + 1))
        elif isinstance(hp, CategoricalHyperparameter):
            return np.random.choice(hp.choices)
        else:
            raise ValueError(f"Unsupported hyperparameter type: {type(hp)}")

    def _get_active_hyperparameters(self, config: dict) -> list[str]:
        active = set()
        conditions = self.configspace.get_conditions()

        # Build a mapping from child hyperparameter name to its condition
        cond_dict = {cond.child.name: cond for cond in conditions}

        changed = True
        iteration = 0
        max_iterations = 100  # Safety limit to prevent infinite loop

        while changed and iteration < max_iterations:
            changed = False
            iteration += 1

            for hp in self.configspace.get_hyperparameters():
                name = hp.name
                if name in active:
                    continue

                if name not in cond_dict:
                    # Unconditional hyperparameters are always active
                    active.add(name)
                    changed = True
                else:
                    # Add hyperparameter if its condition is satisfied under the current config
                    cond = cond_dict[name]
                    if cond.evaluate(config):
                        active.add(name)
                        changed = True

        if iteration >= max_iterations:
            raise RuntimeError("Exceeded maximum iterations in _get_active_hyperparameters. "
                               "This may indicate circular or malformed conditional dependencies.")

        return list(active)

    # Delete all inactive hyperparameters
    def _strip_inactive_hyperparameters(self, config: dict) -> dict:
        active_names = set(self._get_active_hyperparameters(config))
        return {k: v for k, v in config.items() if k in active_names}

    def _generate_n_random_configs(self, n: int):
        configs = []
        for _ in range(n):
            config = self._manual_sample_config()
            configs.append(config)
        return configs
