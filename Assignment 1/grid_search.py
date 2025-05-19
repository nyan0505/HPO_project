"""grid_search.py"""

from ConfigSpace import ConfigurationSpace
from hpo_algorithm import HPOAlgorithm


class GridSearch(HPOAlgorithm):
    """
    Systematically sample the Configuration space as a grid. Applies subsampling
    if there are a large number of categorical variables.
    """

    def __init__(
        self, configspace: ConfigurationSpace, fidelity_param: str, metric: str
    ):
        self.configspace = configspace
        self.fidelity_param = fidelity_param
        self.fidelity_max = float(self.configspace[self.fidelity_param].upper)
        self.metric = metric

    def ask(self) -> tuple[dict, float]:
        pass

    def tell(self) -> None:
        """
        Grid search has no internal state so this doesn't do anything.
        """
