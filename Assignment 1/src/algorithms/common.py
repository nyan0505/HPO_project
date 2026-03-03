"""Shared utilities for Assignment 1 algorithms."""

from __future__ import annotations

from typing import TypeAlias, cast

import numpy as np
from ConfigSpace import ConfigurationSpace
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    Hyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)
from numpy.random._generator import Generator as RNG  # type: ignore

HPValue: TypeAlias = int | float | str
ConfigDict: TypeAlias = dict[str, HPValue]

DONT_SUPPORT_GENERIC_CS = (
    "Here we would support general configspaces for gridsearch, "
    "but it's out of scope for the assignment."
)


def get_param_by_name(cs: ConfigurationSpace, param_name: str) -> Hyperparameter:
    param = cs.get(param_name)
    if param is None:
        raise ValueError(f"Parameter {param_name} is not part of the ConfigurationSpace.")
    return cast(Hyperparameter, param)


def get_hp_dict(configspace: ConfigurationSpace) -> dict[str, Hyperparameter]:
    return {hp.name: hp for hp in configspace.get_hyperparameters()}


def _sample_parameter_random_uniform_float(
    param: Hyperparameter, num_samples: int, rng: RNG
) -> float | list[float]:
    if param.log:
        log_samples = rng.uniform(np.log(param.lower), np.log(param.upper), size=num_samples)
        samples = np.exp(log_samples)
    else:
        samples = rng.uniform(param.lower, param.upper, size=num_samples)
    if num_samples == 1:
        return float(samples[0])
    return list(map(float, samples))


def _sample_parameter_random_uniform_int(
    param: Hyperparameter, num_samples: int, rng: RNG
) -> int | list[int]:
    if param.log:
        log_samples = rng.uniform(np.log(param.lower), np.log(param.upper), size=num_samples)
        samples = np.clip(np.rint(np.exp(log_samples)), param.lower, param.upper).astype(int)
    else:
        samples = rng.integers(param.lower, param.upper, size=num_samples, endpoint=True)
    if num_samples == 1:
        return int(samples[0])
    return list(map(int, samples))


def sample_parameter_random(
    param: Hyperparameter, num_samples: int = 1, random_: RNG | int | None = None
) -> HPValue | list[HPValue]:
    rng = random_ if isinstance(random_, RNG) else np.random.default_rng(random_)

    if isinstance(param, UniformFloatHyperparameter):
        return _sample_parameter_random_uniform_float(param, num_samples, rng)
    if isinstance(param, UniformIntegerHyperparameter):
        return _sample_parameter_random_uniform_int(param, num_samples, rng)
    if isinstance(param, CategoricalHyperparameter):
        samples = rng.choice(param.choices, size=num_samples, replace=True)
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
    config_dict: dict[str, HPValue] = {}
    for param_name in cs.get_all_unconditional_hyperparameters():
        param = get_param_by_name(cs, param_name=param_name)
        config_dict[param_name] = sample_parameter_random(param, random_=random_)

    for param_name in cs.get_all_conditional_hyperparameters():
        param = get_param_by_name(cs, param_name=param_name)
        conditions = cs.get_parent_conditions_of(param)
        if all(cond.evaluate(config_dict) for cond in conditions):
            config_dict[param_name] = sample_parameter_random(param, random_=random_)
    return config_dict
