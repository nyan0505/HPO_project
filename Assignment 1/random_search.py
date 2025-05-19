"""random_search.py"""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, TypeAlias, cast

import numpy as np
from hpo_algorithm import HPOAlgorithm
from numpy.random._generator import Generator as RNG  # type: ignore

if TYPE_CHECKING:  # using type hinting stubs
    from .ConfigSpace import Configuration, ConfigurationSpace
    from .ConfigSpace.conditions import AbstractCondition, EqualsCondition, InCondition
    from .ConfigSpace.configuration_space import Configuration, ConfigurationSpace
    from .ConfigSpace.hyperparameters import (
        CategoricalHyperparameter,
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
        Hyperparameter,
        UniformFloatHyperparameter,
        UniformIntegerHyperparameter,
    )

HPValue: TypeAlias = int | float | str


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


def sample_parameter_random(
    param: Hyperparameter, num_samples: int = 1, random_: RNG | int | None = None
) -> HPValue | list[HPValue]:
    """
    Helper function that does random sampling based on the type of the Hyperparameter.

    If num_samples is 1 it returns a single Hyperparameter value (int, float, string)
    otherwise it returns a list.

    Can optionally either pass an integer or a numpy random Generator object for
    random_.
    """
    if isinstance(random_, RNG):
        _rng = random_
    else:
        _rng = np.random.default_rng(random_)
    assert isinstance(_rng, RNG)

    if isinstance(param, UniformFloatHyperparameter):
        if param.log:
            log_lower = np.log(param.lower)
            log_upper = np.log(param.upper + 1)
            log_samples = _rng.uniform(log_lower, log_upper, size=num_samples)
            samples = np.floor(np.exp(log_samples)).astype(int)
            # Makes the samples all lie in the range [param.lower, param.upper]
            samples = np.clip(samples, param.lower, param.upper)
        else:
            samples = _rng.uniform(param.lower, param.upper, size=num_samples)

        assert samples.shape == (num_samples,)
        if num_samples == 1:
            return float(samples[0])
        return list(map(float, samples))
    if isinstance(param, UniformIntegerHyperparameter):
        if param.log:  # TODO: check if we should replace uniform by integers here
            log_samples = _rng.uniform(
                np.log(param.lower), np.log(param.upper), size=num_samples
            )
            samples = np.exp(log_samples).round().astype(int)
        else:
            samples = _rng.integers(param.lower, param.upper + 1, size=num_samples)

        assert samples.shape == (num_samples,)
        if num_samples == 1:
            return int(samples[0])
        return list(map(int, samples))
    if isinstance(param, CategoricalHyperparameter):
        samples = _rng.choice(param.choices, size=num_samples)
        assert samples.shape == (num_samples,)
        if num_samples == 1:
            return str(samples[0])
        return list(map(str, samples))
    raise NotImplementedError(type(param))


def sample_configspace_random(
    cs: ConfigurationSpace, random_: RNG | int | None = None
) -> Configuration:
    """
    Helper method sampling a single configuration by first iterating through
    the unconditional parameters and then through the conditionals, checking
    if the unconditional parameters already satisfy their conditions.

    This is sufficient for our two datasets as the DAG for the conditions
    only has depth one (conditions only on unconditional parameters).
    """
    config_dict = {}
    # Sample the unconditional hyperparameters
    for param_name in cs.get_all_unconditional_hyperparameters():
        param = get_param_by_name(cs, param_name=param_name)
        config_dict[param_name] = sample_parameter_random(param, random_=random_)
    # Sample the conditional hyperparameters
    for param_name in cs.get_all_conditional_hyperparameters():
        param = get_param_by_name(cs, param_name=param_name)
        if all(
            cond.evaluate(config_dict) for cond in cs.get_parent_conditions_of(param)
        ):
            config_dict[param_name] = sample_parameter_random(param, random_=random_)
    return config_dict


class RandomSearch(HPOAlgorithm):
    """
    Randomly sample the Configuration space.
    """

    def __init__(
        self, configspace: ConfigurationSpace, fidelity_param: str, metric: str
    ):
        self.configspace = configspace
        self.fidelity_param = fidelity_param
        self.metric = metric

    def ask(self) -> tuple[dict, float]:
        config_dict = sample_configspace_random(self.configspace)
        config_dict[self.fidelity_param] = self.pa

    def tell(self, config, result, budget) -> None:
        """
        Random search has no internal state so this doesn't do anything
        """
        pass
