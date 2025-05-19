"""hpo_algorithm.py"""

from abc import ABC, abstractmethod


class HPOAlgorithm(ABC):
    """Baseclass for the 4 hyperparameter optimisation techniques we implement."""

    @abstractmethod
    def ask(self) -> tuple[dict, float]:
        """
        Return the next configuration to sample as well as the budget cost.
        """
        pass

    @abstractmethod
    def tell(self, config, result, budget) -> None:
        """
        Updates the algorithm with the evaluation result of the config.
        """
        pass
