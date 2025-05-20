"""grid_search.py"""

from __future__ import annotations

import itertools
import math
import random
from typing import TYPE_CHECKING, TypeAlias, cast

import matplotlib.pyplot as plt
import numpy as np
from common import DONT_SUPPORT_GENERIC_CS, ConfigDict, HPValue, get_param_by_name
from hpo_algorithm import HPOAlgorithm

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
        budget: float = 1000.0,
    ):
        self.configspace = configspace
        self.fidelity_param = fidelity_param
        # We only evaluate the samples as 50% fidelity due to the larger number of parameters
        # and the relatively small budget.
        if fidelity_param == "trainsize":
            self.fidelity_value = 0.5
        elif fidelity_param == "epoch":
            self.fidelity_value = 89 // 2
        else:
            raise NotImplementedError(DONT_SUPPORT_GENERIC_CS)
        self.fidelity_max = float(self.configspace[self.fidelity_param].upper)
        self.metric = metric
        self.max_param_grid_steps = max_param_grid_steps

        self.budget = budget

        self.configs: list[ConfigDict] = []
        self.current_config_idx = 0  # which config idx we will return on next ask call
        self.generate_grid()

    def generate_grid(self) -> None:
        """
        Generates the internal grid representation for optimisation, only rbv2 and nb310
        are supported.
        """
        if self.fidelity_param == "trainsize":
            self._generate_grid_rbv2()
        elif self.fidelity_param == "epoch":
            self._generate_grid_nb301()
        else:
            self._generate_grid_generic()

    def _generate_grid_generic(self) -> None:
        raise NotImplementedError(DONT_SUPPORT_GENERIC_CS)

    def _generate_grid_nb301(self) -> None:
        budget_per_cfg = self.fidelity_value / self.fidelity_max
        max_cfgs = max(1, int(self.budget / budget_per_cfg))

        uncond = [
            n
            for n in self.configspace.get_all_unconditional_hyperparameters()
            if n != self.fidelity_param
        ]

        per_dim = max(
            1, min(self.max_param_grid_steps, int(max_cfgs ** (1 / len(uncond))))
        )

        uncond_choices = {
            name: sample_parameter_grid(
                get_param_by_name(self.configspace, name), per_dim
            )
            for name in uncond
        }
        cond = self.configspace.get_all_conditional_hyperparameters()
        cond_choices = {
            name: sample_parameter_grid(
                get_param_by_name(self.configspace, name), self.max_param_grid_steps
            )
            for name in cond
        }

        self.configs = []
        for unvals in itertools.product(*(uncond_choices[n] for n in uncond)):
            base = dict(zip(uncond, unvals))

            active = [
                name
                for name in cond
                if all(
                    c.evaluate(base)
                    for c in self.configspace.get_parent_conditions_of(
                        get_param_by_name(self.configspace, name)
                    )
                )
            ]
            if active:
                for cvals in itertools.product(*(cond_choices[n] for n in active)):
                    cfg = base.copy()
                    cfg.update(zip(active, cvals))
                    cfg[self.fidelity_param] = self.fidelity_value
                    self.configs.append(cfg)
                    if len(self.configs) >= max_cfgs:
                        break
            else:
                cfg = base.copy()
                cfg[self.fidelity_param] = self.fidelity_value
                self.configs.append(cfg)

            if len(self.configs) >= max_cfgs:
                break

        print(
            f"Generated {len(self.configs)} deterministic nb301 configs "
            f"(budget each={budget_per_cfg:.3f}, total={(len(self.configs)*budget_per_cfg):.1f}≤{self.budget})"
        )

    def _generate_grid_rbv2(self) -> None:
        # These parameters will be set to their default value so they will not be varied
        # accross the grid sampling.
        fixed_params = [
            "task_id",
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
        # Because booster is the only condition parent we can build a type of ensemble by varying
        # its values and then combining all of those.
        for booster_val in ["gblinear", "gbtree", "dart"]:
            hps: dict[str, HPValue | list[HPValue]] = {"booster": booster_val}
            for param_name in self.configspace.get_all_unconditional_hyperparameters():
                if param_name in ["booster", "trainsize"]:
                    continue
                param = get_param_by_name(self.configspace, param_name=param_name)
                if param_name in fixed_params:
                    hps[param_name] = param.default_value
                else:
                    hps[param_name] = sample_parameter_grid(
                        param, self.max_param_grid_steps
                    )
            for param_name in self.configspace.get_all_conditional_hyperparameters():
                param = get_param_by_name(self.configspace, param_name=param_name)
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

            hps["trainsize"] = self.fidelity_value

            # Turn single values into iterable singletons by wrapping them into a list
            for k, v in hps.items():
                if not isinstance(v, list):
                    hps[k] = [v]

            # Turns the dict of lists a list of ConfigDict objects
            for config_vals in itertools.product(*hps.values()):
                self.configs.append(dict(zip(hps.keys(), config_vals)))
            print(f"Size of configs is {len(self.configs)}")

    def ask(self) -> tuple[dict | None, float | None]:
        if len(self.configs) > self.current_config_idx:
            retval = self.configs[self.current_config_idx]
            return retval, retval[self.fidelity_param] / self.fidelity_max
        return None, None

    def tell(self, *args, **kwargs) -> None:
        """
        The previous "ask" return value was processed so we increment the index
        """
        self.current_config_idx += 1
