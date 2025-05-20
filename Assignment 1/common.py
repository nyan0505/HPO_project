"""common.py"""

from __future__ import annotations

import itertools
import math
import random
from typing import TYPE_CHECKING, TypeAlias, cast

import matplotlib.pyplot as plt
import numpy as np
from hpo_algorithm import HPOAlgorithm

HPValue: TypeAlias = int | float | str
ConfigDict: TypeAlias = dict[str, HPValue]

DONT_SUPPORT_GENERIC_CS = "Here we would support general configspaces for gridsearch, but it's out of scope for the assignment."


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


def get_param_by_name(cs: ConfigurationSpace, param_name: str) -> Hyperparameter:
    """
    Helper function that unwraps the optional we get from ConfigSpace.get and
    improves type hinting by forcing return type to be Hyperparameter
    """
    param = cs.get(param_name)
    if param is None:
        raise ValueError(
            f"Parameter {param_name} is not part of the ConfigurationSpace."
        )
    return cast(Hyperparameter, param)
