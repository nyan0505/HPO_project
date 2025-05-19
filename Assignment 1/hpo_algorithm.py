"""hpo_algorithm.py"""

from abc import ABC, abstractmethod


class HPOAlgorithm(ABC):
    """Baseclass for the 4 hyperparameter optimisation techniques we implement."""

    @abstractmethod
    def ask(self) -> tuple[dict, float]:
        """
        For RandomSearch and Baysian Optimisation this returns the next configuration to
        check.

        For GridSearch and SuccessiveHalving this returns the final best config as well as
        its cost.
        """

    @abstractmethod
    def tell(self, config, result, budget) -> None:
        """
        Updates the algorithm with the evaluation result of the config.

        For RandomSearch and GridSearch this does not do anything as those do not have
        any internal state that gets updated after sampling.
        """
