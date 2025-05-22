"""Daniel Sinkin 367316 (daniel.sinkin@rwth-aachen.de)"""

from numpy.random._generator import Generator as RNG  # type: ignore
from yahpo_gym import BenchmarkSet


class Configuration: ...  # Stubs for LSP


class ConfigurationSpace: ...  # Stubs for LSP


class Hyperparameter: ...  # Stubs for LSP


from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple, TypeAlias, cast

import matplotlib.pyplot as plt
import numpy as np
from ConfigSpace.conditions import AbstractCondition, EqualsCondition, InCondition
from ConfigSpace.configuration_space import Configuration, ConfigurationSpace
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Hyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)
from random_search import RandomSearch

scenario = "rbv2_xgboost"
instance = "16"
fidelity_param = "timetrain"
metric = "acc"

HPValue: TypeAlias = int | float | str

total_budget = 1000.0

bench = BenchmarkSet(scenario, instance)
cs: ConfigurationSpace = bench.config_space

optimiser = RandomSearch(
    cs=cs, total_budget=total_budget, min_fidelity=0.0, max_fidelity=0.0
)

_rng: RNG = np.random.default_rng()


def ConfigurationSpace_get(cs: ConfigurationSpace, param_name: str) -> Hyperparameter:
    param = cs.get(param_name)
    if param is None:
        raise ValueError(
            f"Parameter {param_name} is not part of the ConfigurationSpace."
        )
    return cast(Hyperparameter, param)


ensemble_parameters = ["booster"]
assert all(
    isinstance(ConfigurationSpace_get(cs, param_name), CategoricalHyperparameter)
    for param_name in ensemble_parameters
)
ensembles: dict[str, tuple[str, ...]] = {
    param_name: ConfigurationSpace_get(cs, param_name).choices  # type: ignore
    for param_name in ensemble_parameters
}


def sample_parameter_random(
    param: Hyperparameter, num_samples: int = 1, random_: RNG | int | None = None
) -> HPValue | list[HPValue]:
    """
    For size can pass anything that numpy would accept as a shape as we directly pipe it into
    corresponding numpy calls.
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
        else:
            return list(map(float, samples))
    elif isinstance(param, UniformIntegerHyperparameter):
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
        else:
            return list(map(int, samples))
    elif isinstance(param, CategoricalHyperparameter):
        samples = _rng.choice(param.choices, size=num_samples)
        assert samples.shape == (num_samples,)
        if num_samples == 1:
            return str(samples[0])
        else:
            return list(map(str, samples))
    else:
        raise NotImplementedError(type(param))


def sample_parameter_grid(param: Hyperparameter, num_samples: int) -> list[HPValue]:
    """
    Categorical Hyperparameters are sampled like (non-log) integers with the order induced by what
    param.choices gives us (basically we sample range(len(param.choices))).

    For categorical and integer HyperParameter if number of possible values <= num_samples then
    all values are returned.
    """
    if isinstance(param, UniformFloatHyperparameter):
        if param.log:
            log_lower: float = np.log(param.lower)
            log_upper: float = np.log(param.upper)

            samples = np.exp(np.linspace(log_lower, log_upper, num=num_samples))
            return list(map(float, samples))
        else:
            samples = np.linspace(param.lower, param.upper, num=num_samples)
            return list(map(float, samples))
    elif isinstance(param, UniformIntegerHyperparameter):
        if param.log:
            if param.lower <= 0:
                raise ValueError(
                    "Log-uniform integer sampling requires lower > 0 "
                    f"(got lower={param.lower})."
                )

            oversample_factor = 8
            raw = np.geomspace(
                param.lower,
                param.upper,
                num=max(num_samples * oversample_factor, num_samples),
                dtype=float,
            )

            vals = np.clip(np.rint(raw).astype(int), param.lower, param.upper)

            if len(vals) > num_samples:
                idx = np.linspace(0, len(vals) - 1, num=num_samples, dtype=int)
                vals = [vals[i] for i in idx]

            assert all(
                x < y for x, y in zip(vals, vals[1:])
            ), "Sampling produced non-monotone sequence"

            return list(map(int, vals))
        else:
            if param.upper - param.lower + 1 <= num_samples:
                return list(range(param.lower, param.upper))
            samples = np.linspace(param.lower, param.upper, num=num_samples, dtype=int)
            assert len(samples) == num_samples
            return list(map(int, samples))
    elif isinstance(param, CategoricalHyperparameter):
        if len(param.choices) <= num_samples:
            return list(map(str, param.choices))
        sample_idxs = np.linspace(0, len(param.choices) - 1, num=num_samples, dtype=int)
        assert len(sample_idxs) == num_samples
        return [str(param.choices[idx]) for idx in sample_idxs]
    else:
        raise NotImplementedError(f"{type(param)}")


for ensemble_name in ensemble_parameters:
    print(f"Ensemble Class: {ensemble_name}")
    ensemble = ConfigurationSpace_get(cs, ensemble_name)
    assert isinstance(ensemble, CategoricalHyperparameter)
    for ensemble_value in ensemble.choices:
        print(f"Ensemble: {ensemble_name} = {ensemble_value}")
        for param_name in cs.get_all_unconditional_hyperparameters():
            param = ConfigurationSpace_get(cs, param_name)
            if isinstance(param, UniformFloatHyperparameter):
                print(f"'{param_name}' is a UniformFloatHyperparameter")
                print(f"\t{param.lower=}")
                print(f"\t{param.upper=}")
                print(f"\t{param.default_value=}")
                print(f"\tIs log = {param.log}")
                if param.log:
                    log_samples = _rng.uniform(
                        np.log(param.lower), np.log(param.upper), size=(10,)
                    )
                    samples = np.exp(log_samples)
                else:
                    samples = _rng.uniform(param.lower, param.upper, size=(10,))
                print(f"\tExample samplings: {samples}")
            elif isinstance(param, UniformIntegerHyperparameter):
                print(f"'{param_name}' is a UniformIntegerHyperparameter")
                print(
                    f"\tRange [{param.lower}, {param.upper}] (default = {param.default_value}), {param.log=}"
                )
                if param.log:
                    log_samples = _rng.uniform(
                        np.log(param.lower), np.log(param.upper), size=(10,)
                    )
                    samples = np.exp(log_samples).round().astype(int)
                else:
                    samples = _rng.integers(param.lower, param.upper + 1, size=(10,))
                print(f"\tExample samplings: {samples}")
            elif isinstance(param, CategoricalHyperparameter):
                print(f"'{param_name}' is a CategoricalHyperparameter")
                if param.num_choices < 5:
                    print(f"\t{param.num_choices} Choices: {param.choices}")
                else:
                    print(
                        f"\t{param.num_choices} Choices: (..., '{param.default_value}', ...)"
                    )
                print(f"\t{param.default_value=}")
            else:
                raise NotImplementedError(type(param))


def random_search_sampling_all_configs(
    cs: ConfigurationSpace, n_samples: int, random_=None
) -> list[Configuration]:
    confs = [None] * n_samples
    for i in range(n_samples):
        hps = {}
        for param_name in cs.get_all_unconditional_hyperparameters():
            param = ConfigurationSpace_get(cs, param_name=param_name)
            hps[param_name] = sample_parameter_random(param, random_=random_)
        for param_name in cs.get_all_conditional_hyperparameters():
            param = ConfigurationSpace_get(cs, param_name=param_name)
            if all(cond.evaluate(hps) for cond in cs.get_parent_conditions_of(param)):
                hps[param_name] = sample_parameter_random(param, random_=random_)
        conf = Configuration(configuration_space=cs, values=hps)
        confs[i] = conf
    return confs


def random_search_sampling(
    cs: ConfigurationSpace,
    budget: float = 1000.0,
    metric_=metric,
    minimize_metric: bool = False,
    random_=None,
) -> Optional[tuple[Configuration, float]]:
    remaining_budget = budget
    best_conf = None
    best_metric = None
    while True:
        hps = {}
        for param_name in cs.get_all_unconditional_hyperparameters():
            param = ConfigurationSpace_get(cs, param_name=param_name)
            hps[param_name] = sample_parameter_random(param, random_=random_)
        for param_name in cs.get_all_conditional_hyperparameters():
            param = ConfigurationSpace_get(cs, param_name=param_name)
            if all(cond.evaluate(hps) for cond in cs.get_parent_conditions_of(param)):
                hps[param_name] = sample_parameter_random(param, random_=random_)
        conf = Configuration(configuration_space=cs, values=hps)
        conf["trainsize"] = 0.03
        evaluated = bench.objective_function(conf)[0]
        new_metric = evaluated[metric_]
        remaining_budget -= 1.0
        if remaining_budget <= 0.0:
            break
        if best_conf is None:
            best_conf = conf
            best_metric = evaluated[metric_]
        elif (minimize_metric and new_metric < best_metric) or (
            not minimize_metric and new_metric > best_metric
        ):
            best_conf = conf
            best_metric = new_metric
    if best_conf is None:
        return None
    return best_conf, best_metric
