from ConfigSpace import ConfigurationSpace
from src.algorithms.common import sample_configspace_random
from src.algorithms.hpo_algorithm import HPOAlgorithm
import numpy as np


class SuccessiveHalving(HPOAlgorithm):
    def __init__(self, configspace: ConfigurationSpace, fidelity_param: str, metric: str):
        self.configspace = configspace
        self.fidelity_param = fidelity_param
        self.metric = metric

        if fidelity_param == "epoch":
            self.min_budget, self.max_budget = 1, 81
            self.eta = 2.0
        elif fidelity_param == "trainsize":
            self.min_budget, self.max_budget = 0.1, 1.0
            self.eta = 1.5
        else:
            raise NotImplementedError(f"Unsupported fidelity parameter: {fidelity_param}")

        self.seed = 0
        self._rng = None

        self.initial_num_configs = 16
        self.current_configs = [self._sample_random_config() for _ in range(self.initial_num_configs)]
        self.rung = 0
        self.max_rung = int(
            np.floor(np.log(self.max_budget / self.min_budget) / np.log(self.eta))
        )
        self.pending_idx = 0
        self.current_rung_results: list[tuple[dict, float]] = []

    def _budget_for_rung(self, rung: int) -> float:
        budget = self.min_budget * (self.eta ** rung)
        budget = min(budget, self.max_budget)
        if self.fidelity_param == "epoch":
            return int(round(budget))
        return float(round(budget, 3))

    def ask(self) -> tuple[dict | None, float | None]:
        """Return next configuration and current rung budget."""
        if self.rung > self.max_rung or not self.current_configs:
            return None, None

        if self.pending_idx >= len(self.current_configs):
            return None, None

        config = self.current_configs[self.pending_idx]
        budget = self._budget_for_rung(self.rung)
        config_with_fidelity = dict(config)
        config_with_fidelity[self.fidelity_param] = budget
        return config_with_fidelity, budget

    def tell(self, config, val, budget) -> None:
        """Store one result and promote top configurations when a rung finishes."""
        config_cleaned = {k: v for k, v in config.items() if k != self.fidelity_param}

        self.current_rung_results.append((config_cleaned, float(val)))
        self.pending_idx += 1

        if self.pending_idx >= len(self.current_configs):
            if self.rung >= self.max_rung:
                self.current_configs = []
                return

            sorted_configs = sorted(
                self.current_rung_results,
                key=lambda item: item[1],
                reverse=True,
            )
            num_promoted = max(1, int(np.floor(len(sorted_configs) / self.eta)))
            self.current_configs = [cfg for cfg, _ in sorted_configs[:num_promoted]]

            self.rung += 1
            self.pending_idx = 0
            self.current_rung_results = []

    def _get_rng(self):
        if self._rng is None:
            self._rng = np.random.default_rng(self.seed)
        return self._rng

    def _sample_random_config(self) -> dict:
        """
        Sample a full configuration from the config space.
        Handles both unconditional and conditional parameters.
        """
        return sample_configspace_random(self.configspace, random_=self._get_rng())
