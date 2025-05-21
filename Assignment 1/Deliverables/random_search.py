"""random_search.py"""

from typing import TYPE_CHECKING, TypeAlias, cast

import numpy as np
from common import DONT_SUPPORT_GENERIC_CS, HPValue, get_param_by_name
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
from numpy.random._generator import Generator as RNG  # type: ignore


def _sample_parameter_random_uniform_float(
    param: Hyperparameter, num_samples: int, rng: RNG
) -> float | list[float]:
    """
    Helper function that samples a uniform integer, either as uniform log or normal uniform.

    Either returns a single float if num_samples is 1 or a list of floats of length num_samples.

    Have to pass a numpy.Generator for the random generation to assure reproducibility.
    """
    if param.log:
        log_samples = rng.uniform(
            np.log(param.lower), np.log(param.upper), size=num_samples
        )
        samples = np.exp(log_samples)
    else:
        samples = rng.uniform(param.lower, param.upper, size=num_samples)
    assert samples.shape == (num_samples,)
    if num_samples == 1:
        return float(samples[0])
    return list(map(float, samples))


def _sample_parameter_random_uniform_int(
    param: Hyperparameter, num_samples: int, rng: RNG
) -> int | list[int]:
    """
    Helper function that samples a uniform integer, either as uniform log or normal uniform.

    Either returns a single integer if num_samples is 1 or a list of ints of length num_samples.

    Have to pass a numpy.Generator for the random generation to assure reproducibility.
    """
    if param.log:
        log_samples = rng.uniform(
            np.log(param.lower), np.log(param.upper), size=num_samples
        )
        samples = np.clip(
            np.rint(np.exp(log_samples)), param.lower, param.upper
        ).astype(int)
    else:
        samples = rng.integers(
            param.lower, param.upper, size=num_samples, endpoint=True
        )
    assert samples.shape == (num_samples,)
    if num_samples == 1:
        return int(samples[0])
    return list(map(int, samples))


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
        rng = random_
    else:
        rng = np.random.default_rng(random_)
    assert isinstance(rng, RNG)

    if isinstance(param, UniformFloatHyperparameter):
        return _sample_parameter_random_uniform_float(param, num_samples, rng)
    if isinstance(param, UniformIntegerHyperparameter):
        return _sample_parameter_random_uniform_int(param, num_samples, rng)
    if isinstance(param, CategoricalHyperparameter):
        samples = rng.choice(param.choices, size=num_samples, replace=True)
        assert samples.shape == (num_samples,)
        if num_samples == 1:
            return str(samples[0])
        return list(map(str, samples))
    if isinstance(param, Constant):
        if num_samples == 1:
            return param.value
        return [param.value] * num_samples
    raise NotImplementedError(type(param))


def sample_configspace_random(
    cs: ConfigurationSpace, random_: RNG | int | None = None
) -> dict[str, HPValue]:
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
        conditions = cs.get_parent_conditions_of(param)
        # Check all conditions that this parameter has to satisfy, if all of them are
        # satisfied then we sample that parameter
        if all(cond.evaluate(config_dict) for cond in conditions):
            config_dict[param_name] = sample_parameter_random(param, random_=random_)
    return config_dict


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
        # We sample with max fidelity
        config_dict[self.fidelity_param] = self.fidelity_max
        return config_dict, config_dict[self.fidelity_param] / self.fidelity_max

    def tell(self, *args, **kwargs) -> None:
        """
        Random search has no internal state so this doesn't do anything.
        """
