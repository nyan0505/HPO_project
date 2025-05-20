"""grid_search.py"""

from __future__ import annotations

import itertools
import math
import random
from typing import TYPE_CHECKING, TypeAlias, cast

import matplotlib.pyplot as plt
import numpy as np
from hpo_algorithm import HPOAlgorithm

HPValue: TypeAlias = int | float | str

if TYPE_CHECKING:  # using type hinting stubs
    from .ConfigSpace import Configuration, ConfigurationSpace
    from .ConfigSpace.conditions import AbstractCondition, EqualsCondition, InCondition
    from .ConfigSpace.configuration_space import (
        Configuration,
        ConfigurationSpace,
    )
    from .ConfigSpace.hyperparameters import (
        CategoricalHyperparameter,
        Constant,
        Hyperparameter,
        UniformFloatHyperparameter,
        UniformIntegerHyperparameter,
    )
else:
    from ConfigSpace import Configuration, ConfigurationSpace
    from ConfigSpace.conditions import AbstractCondition, EqualsCondition, InCondition
    from ConfigSpace.configuration_space import Configuration, ConfigurationSpace
    from ConfigSpace.hyperparameters import (
        CategoricalHyperparameter,
        Constant,
        Hyperparameter,
        UniformFloatHyperparameter,
        UniformIntegerHyperparameter,
    )


def ConfigurationSpace_get(cs: ConfigurationSpace, param_name: str) -> Hyperparameter:
    param = cs.get(param_name)
    if param is None:
        raise ValueError(
            f"Parameter {param_name} is not part of the ConfigurationSpace."
        )
    return cast(Hyperparameter, param)


def sample_parameter_grid(param: Hyperparameter, num_samples: int = 5) -> list[HPValue]:
    if num_samples < 1:
        raise ValueError("num_samples must be ≥ 1")

    if isinstance(param, UniformFloatHyperparameter):
        if param.log:
            log_grid = np.linspace(
                np.log(param.lower), np.log(param.upper), num_samples, dtype=np.float64
            )
            grid = np.exp(log_grid)
        else:
            grid = np.linspace(param.lower, param.upper, num_samples, dtype=np.float64)
        return list(map(float, grid))
    if isinstance(param, UniformIntegerHyperparameter):
        full_range = np.arange(param.lower, param.upper + 1, dtype=int)
        if full_range.size <= num_samples:
            return list(map(int, full_range))
        idxs = np.linspace(0, full_range.size - 1, num_samples)
        unique_idxs = sorted({int(round(i)) for i in idxs})
        return [int(full_range[i]) for i in unique_idxs]
    if isinstance(param, CategoricalHyperparameter):
        choices = list(param.choices)
        n = len(choices)
        if n <= num_samples:
            return choices
        idxs = np.linspace(0, n - 1, num_samples)
        unique_idxs = sorted({int(round(i)) for i in idxs})
        return [choices[i] for i in unique_idxs]
    if isinstance(param, Constant):
        return [param.value]
    raise NotImplementedError(f"Grid sampling not implemented for {type(param)}")


class GridSearch(HPOAlgorithm):
    """
    Systematically sample the Configuration space as a grid. Applies subsampling
    if there are a large number of categorical variables.
    """

    def __init__(
        self,
        configspace: ConfigurationSpace,
        fidelity_param: str,
        metric: str,
        max_param_grid_steps: int = 4,
    ):
        self.configspace = configspace
        self.fidelity_param = fidelity_param
        self.fidelity_max = float(self.configspace[self.fidelity_param].upper)
        self.metric = metric
        self.max_param_grid_steps = max_param_grid_steps

        self.configs = []
        self.current_config_idx = 0  # which config idx we will return on next ask call
        self.generate_grid()

    def generate_grid(self) -> None:
        if self.fidelity_param == "trainsize":
            self._generate_grid_rbv2()
        elif self.fidelity_param == "epoch":
            self._generate_grid_nb301()
        else:
            self._generate_grid_generic()

    def _generate_grid_generic(self) -> None:
        raise NotImplementedError(
            "Here we would support general params for gridsearch, but it's out of scope for assignment."
        )

    def _generate_grid_nb301(self) -> None:
        pass

    def _generate_grid_rbv2(self) -> None:
        fixed_params = [
            "booster",
            "task_id",
            "trainsize",
            "repl",
            "subsample",
            "nrounds",
            "num.impute.selected.cpo",
            "max_depth",
            "colsample_bytree",
            "skip_drop",
            "rate_drop",
            "colsample_bylevel",
        ]
        for booster_val in ["gblinear", "gbtree", "dart"]:
            hps: dict[str, HPValue | list[HPValue]] = {"booster": booster_val}
            for param_name in self.configspace.get_all_unconditional_hyperparameters():
                if param_name == "booster":
                    continue
                param = ConfigurationSpace_get(self.configspace, param_name=param_name)
                if param_name in fixed_params:
                    hps[param_name] = param.default_value
                else:
                    hps[param_name] = sample_parameter_grid(
                        param, self.max_param_grid_steps
                    )
            for param_name in self.configspace.get_all_conditional_hyperparameters():
                param = ConfigurationSpace_get(self.configspace, param_name=param_name)
                if all(
                    cond.evaluate(hps)
                    for cond in self.configspace.get_parent_conditions_of(param)
                ):
                    if param_name in fixed_params:
                        hps[param_name] = param.default_value
                    else:
                        hps[param_name] = sample_parameter_grid(
                            param, self.max_param_grid_steps
                        )
            # Running with half fidelity to be able to cover sufficient number of cases
            hps["trainsize"] = 0.5

            # Turn single values into iterable singletons
            for k, v in hps.items():
                if not isinstance(v, list):
                    hps[k] = [v]

            # Turns the dict of lists into a list of dicts with HPValue values instead of lists
            for config_vals in itertools.product(*hps.values()):
                self.configs.append(dict(zip(hps.keys(), config_vals)))
            print(f"Size of configs is {len(self.configs)}")

    def ask(self) -> tuple[dict | None, float | None]:
        if len(self.configs) > self.current_config_idx:
            retval = self.configs[self.current_config_idx]
            self.current_config_idx += 1
            return retval, retval["trainsize"]
        return None, None

    def tell(self, *args, **kwargs) -> None:
        """
        Grid search has no internal state so this doesn't do anything.
        """
