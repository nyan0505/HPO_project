"""random_search.py"""

import numpy as np
from src.algorithms.common import (
    DONT_SUPPORT_GENERIC_CS,
    sample_configspace_random,
)
from ConfigSpace import ConfigurationSpace
from src.algorithms.hpo_algorithm import HPOAlgorithm


class RandomSearch(HPOAlgorithm):
    """
    This optimiser randomly samples the configuration space to generate configurations.
    We fix the fidelity to be 50% of the maximal fidelity.
    """

    def __init__(
        self, configspace: ConfigurationSpace, fidelity_param: str, metric: str
    ):
        self.configspace = configspace
        self.fidelity_param = fidelity_param
        if self.fidelity_param == "trainsize":
            self.fidelity_value = 0.5
        elif self.fidelity_param == "epoch":
            self.fidelity_value = 89 // 2
        else:
            raise NotImplementedError(DONT_SUPPORT_GENERIC_CS)
        self.fidelity_max = self.configspace[self.fidelity_param].upper
        self.metric = metric
        self.seed = 0
        self._rng = None

    def ask(self) -> tuple[dict, float]:
        """
        Returns a configuration and the budget for that configuration (given as the fidelity
        of the configuration divided by the maximal fidelity).

        The sampling first samples all unconditional parameters and then iterates through the
        conditional parameters, checking if the unconditional parameters satisfy the conditions.

        Because this is only designed for the two provided datasets we rely on the assumption
        that the DAG is only one level deep in the sense that all conditional parameters
        only depend on the unconditional parameters and not on other conditional parameters.
        This is the reason why that iterative approach works.
        """
        if self._rng is None:
            self._rng = np.random.default_rng(self.seed)
        config_dict = sample_configspace_random(self.configspace, random_=self._rng)
        # We evaluate at fixed fidelity
        config_dict[self.fidelity_param] = self.fidelity_value
        return config_dict, config_dict[self.fidelity_param] / self.fidelity_max

    def tell(self, *args, **kwargs) -> None:
        """
        Random search has no internal state so this doesn't do anything.
        """
