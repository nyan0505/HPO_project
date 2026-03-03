"""hpo_algorithm.py"""

from abc import ABC, abstractmethod


class HPOAlgorithm(ABC):
    """Baseclass for the 4 hyperparameter optimisation techniques we implement."""

    @abstractmethod
    def ask(self) -> tuple[dict | None, float | None]:
        """
        For RandomSearch, GridSearch and Baysian Optimisation this returns the next configuration to
        check.

        For SuccessiveHalving this returns the final best config as well as
        its cost.
        """

    @abstractmethod
    def tell(self, config, result, budget) -> None:
        """
        Updates the algorithm with the evaluation result of the config.
        """
