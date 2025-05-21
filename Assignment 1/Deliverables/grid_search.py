"""grid_search.py"""

import itertools
import math
import random
from typing import TYPE_CHECKING, TypeAlias, cast

import matplotlib.pyplot as plt
import numpy as np
from common import DONT_SUPPORT_GENERIC_CS, ConfigDict, HPValue, get_param_by_name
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
from hpo_algorithm import HPOAlgorithm


def sample_parameter_grid(param: Hyperparameter, num_samples: int = 5) -> list[HPValue]:
    """
    Helper method that samples the parameter in a grad. Returns a list.

    For (log) uniform float we always get a list of num_samples elements.

    For (log) uniform integer and categorical values we either get num_samples elements in the
    returned list or if the maximal number of distinct values is less than num_samples
    then we return a list will all possible values.
    """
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

    The grid is generated deterministically at class creation, only the two
    provided datasets are supported. When invoking ask the next element of the
    grid is provided, when tell is invoked the current grid index gets incremented.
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
        Generates the internal grid representation for optimisation, we explicitly decide on a
        subsampling schema and only support the two provided datasets.
        """
        if self.fidelity_param == "trainsize":
            self._generate_grid_rbv2()
        elif self.fidelity_param == "epoch":
            self._generate_grid_nb301()
        else:
            self._generate_grid_generic()

    def _generate_grid_generic(self) -> None:
        """We do not support any datasets except for the provided two."""
        raise NotImplementedError(DONT_SUPPORT_GENERIC_CS)

    def _generate_grid_nb301(self) -> None:
        """
        Generates the grid for the rbv2 dataset.

        This grid is deterministically creates by first sampling unconditionals
        and then building up all the combinations from the satisfied conditionals.
        """
        # How much budget we have per configuration
        budget_per_config = self.fidelity_value / self.fidelity_max
        # How many configs we can generate with our budget
        config_target = max(1, int(self.budget / budget_per_config))

        # All unconditional params except for the fidelity param
        unconditionals = [
            param_name
            for param_name in self.configspace.get_all_unconditional_hyperparameters()
            if param_name != "epoch"
        ]

        # Compute how many samples per unconditional param we can take
        potential_steps = int(config_target ** (1 / len(unconditionals)))
        steps_target = min(self.max_param_grid_steps, potential_steps)
        samples_per_dimension = max(1, steps_target)

        # Generate a dict of lists containing the unconditional parameter choices
        unconditional_choices: dict[str, list[HPValue]] = {
            name: sample_parameter_grid(
                get_param_by_name(self.configspace, name), samples_per_dimension
            )
            for name in unconditionals
        }

        # Generate a dict of lists containing the potential conditional parameter choices
        conditionals = self.configspace.get_all_conditional_hyperparameters()
        conditional_choices = {
            param_name: sample_parameter_grid(
                get_param_by_name(self.configspace, param_name),
                self.max_param_grid_steps,
            )
            for param_name in conditionals
        }

        self.configs = []

        # Generates a Cartesian product over the conditional choices
        for unconditonal_value in itertools.product(
            *(unconditional_choices[n] for n in unconditionals)
        ):
            # For a particular choice of unconditionals we build out all possible conditionals
            unconditional_dict = dict(zip(unconditionals, unconditonal_value))

            # Get a list of conditional parameters for which the unconditionals satisfy all
            # conditions.
            active_conditionals = []
            for param_name in conditionals:
                param = get_param_by_name(self.configspace, param_name)
                # Check all parent conditions
                if all(
                    cond.evaluate(unconditional_dict)
                    for cond in self.configspace.get_parent_conditions_of(param)
                ):
                    # The unconditional params satisfy all conditions so we add this parameter
                    active_conditionals.append(param_name)

            if len(active_conditionals) > 0:
                # Generate all possible valid conditionals for the configuration
                for condition_values in itertools.product(
                    *(conditional_choices[n] for n in active_conditionals)
                ):
                    # Build conditional choices on top of the current unconditional choice
                    cfg = unconditional_dict.copy()
                    cfg.update(zip(active_conditionals, condition_values))
                    cfg[self.fidelity_param] = self.fidelity_value

                    # Put this whole config into the generated grid
                    self.configs.append(cfg)
                    # Stop the generating if we have enough configs
                    if len(self.configs) >= config_target:
                        break
            else:
                # We don't have any active conditional parameters.
                cfg = unconditional_dict.copy()
                cfg[self.fidelity_param] = self.fidelity_value
                self.configs.append(cfg)

            if len(self.configs) >= config_target:
                break

        print(f"Size of configs is {len(self.configs)}")

    def _generate_grid_rbv2(self) -> None:
        """Generates the grid for the rbv2 dataset."""
        # These parameters will be set to their default value so they will not be varied
        # accross the grid sampling. This is done to reduce the effect of the curse of
        # dimensionality.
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
            # Fix the particulr booster value
            hps: dict[str, HPValue | list[HPValue]] = {"booster": booster_val}
            # Build out the unconditional parameters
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
            # Check which of the conditional parameters are satisfied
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
        """
        Returns the next configuration in the predefined grid if the grid is not done, otherwise
        it just returns None, None.
        """
        if len(self.configs) > self.current_config_idx:
            retval = self.configs[self.current_config_idx]
            return retval, retval[self.fidelity_param] / self.fidelity_max
        return None, None

    def tell(self, *args, **kwargs) -> None:
        """
        The previous "ask" return value was processed so we increment the grid index.
        """
        self.current_config_idx += 1
