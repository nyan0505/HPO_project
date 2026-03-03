import math
import os
from typing import Literal

import numpy as np
import openturns as ot
import pandas as pd

from sms_emoa import (
    Individual,
    _clip_vector_to_cs,
    _config_to_vector,
    _evaluate_individual,
    _fast_non_dominated_sort,
    _hypervolume_2d,
    _least_hv_contributor,
    _polynomial_mutation,
    _reduce_one,
)

Criterion = Literal["mean", "lb"]


def _build_kriging_model(X_train: list[list[float]], y_train: list[float]):
    dimension = len(X_train[0])
    X = ot.Sample([ot.Point(x) for x in X_train])
    Y = ot.Sample([ot.Point([y]) for y in y_train])

    basis = ot.ConstantBasisFactory(dimension).build()
    covariance_model = ot.SquaredExponential([0.1] * dimension, [1.0])

    algorithm = ot.KrigingAlgorithm(X, Y, covariance_model, basis)
    try:
        algorithm.run()
        return algorithm.getResult()
    except Exception:
        return {
            "fallback": True,
            "mean": float(np.mean(y_train)),
            "std": float(np.std(y_train) + 1e-8),
        }


def _predict_mean_and_std(model, x_vec: np.ndarray) -> tuple[float, float]:
    if isinstance(model, dict) and model.get("fallback"):
        return float(model["mean"]), float(model["std"])

    point = ot.Point(x_vec.tolist())
    mean = float(model.getMetaModel()(point)[0])
    var = float(model.getConditionalCovariance(point)[0, 0])
    std = math.sqrt(max(var, 0.0))
    return mean, std


def _surrogate_objectives(
    x_vec: np.ndarray,
    acc_model,
    runtime_model,
    criterion: Criterion,
    omega: float,
) -> tuple[float, float]:
    acc_mean, acc_std = _predict_mean_and_std(acc_model, x_vec)
    run_mean, run_std = _predict_mean_and_std(runtime_model, x_vec)

    if criterion == "mean":
        score_acc = acc_mean
        score_runtime = run_mean
    else:
        # LBI-style optimistic edge of interval boxes.
        # For maximizing accuracy, optimistic surrogate is upper edge.
        # For minimizing runtime, optimistic surrogate is lower edge.
        score_acc = acc_mean + omega * acc_std
        score_runtime = run_mean - omega * run_std

    # Convert to minimization objective tuple used by SMS-EMOA internals.
    return (-float(score_acc), float(score_runtime))


def _mli_or_lbi_improvement(
    base_front_points: list[tuple[float, float]],
    surrogate_point: tuple[float, float],
) -> float:
    if not base_front_points:
        return 0.0

    combined = base_front_points + [surrogate_point]
    max_f1 = max(point[0] for point in combined)
    max_f2 = max(point[1] for point in combined)
    ref = (max_f1 + 1.0, max_f2 + 1.0)

    hv_before = _hypervolume_2d(base_front_points, ref)
    hv_after = _hypervolume_2d(combined, ref)
    return max(0.0, hv_after - hv_before)


def _filter_candidate_by_mli_lbi(
    candidates: list[np.ndarray],
    population: list[Individual],
    acc_model,
    runtime_model,
    criterion: Criterion,
    omega: float,
) -> np.ndarray:
    objectives = [ind.objectives for ind in population]
    fronts = _fast_non_dominated_sort(objectives)

    # Paper behavior: if all improvements are zero for current front,
    # consider fronts of lower dominance level.
    for front in fronts:
        front_points = [objectives[idx] for idx in front]
        improvements = []
        for cand in candidates:
            surrogate_point = _surrogate_objectives(
                cand,
                acc_model,
                runtime_model,
                criterion,
                omega,
            )
            improvements.append(_mli_or_lbi_improvement(front_points, surrogate_point))

        max_improvement = max(improvements)
        if max_improvement > 0.0:
            best_idx = int(np.argmax(improvements))
            return candidates[best_idx]

    # Fallback: choose candidate with best surrogate objective scalarization
    scalar_scores = []
    for cand in candidates:
        f1, f2 = _surrogate_objectives(cand, acc_model, runtime_model, criterion, omega)
        scalar_scores.append(-(f1 + f2))
    return candidates[int(np.argmax(scalar_scores))]


def run_sms_emoa_with_kriging(
    df: pd.DataFrame,
    cs,
    pop_size: int,
    n_gen: int,
    target_name: str,
    criterion: Criterion = "mean",
    lambda_: int = 20,
    omega: float = 1.96,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    population: list[Individual] = []
    X_train: list[list[float]] = []
    y_acc: list[float] = []
    y_runtime: list[float] = []

    for _ in range(pop_size):
        cfg = cs.sample_configuration()
        vec = _clip_vector_to_cs(_config_to_vector(cfg.get_dictionary(), cs), cs)
        ind = _evaluate_individual(vec, cs, df, target_name)
        population.append(ind)
        X_train.append(vec.tolist())
        y_acc.append(ind.accuracy)
        y_runtime.append(ind.runtime)

    acc_model = _build_kriging_model(X_train, y_acc)
    runtime_model = _build_kriging_model(X_train, y_runtime)

    for _ in range(n_gen):
        # Step 5: draw one parent randomly from current population.
        parent = population[int(rng.integers(0, len(population)))]

        # Step 6: generate lambda candidates via mutation of parent.
        candidates = [
            _polynomial_mutation(parent.vector.copy(), cs, rng)
            for _ in range(lambda_)
        ]

        # Step 7-8: approximate candidates and filter best by MLI/LBI.
        chosen = _filter_candidate_by_mli_lbi(
            candidates,
            population,
            acc_model,
            runtime_model,
            criterion,
            omega,
        )

        # Step 9-10: precise evaluation and DB update.
        real_ind = _evaluate_individual(chosen, cs, df, target_name)
        population.append(real_ind)

        # Step 11: SMS-EMOA Reduce on (mu+1) population.
        population = _reduce_one(population)

        X_train.append(chosen.tolist())
        y_acc.append(real_ind.accuracy)
        y_runtime.append(real_ind.runtime)

        acc_model = _build_kriging_model(X_train, y_acc)
        runtime_model = _build_kriging_model(X_train, y_runtime)

    return pd.DataFrame(
        [
            {
                "config": ind.config,
                "accuracy": round(ind.accuracy, 6),
                "runtime": round(ind.runtime, 6),
            }
            for ind in population
        ]
    )


def run_multiple_sms_emoa_with_kriging(
    df,
    cs,
    pop_size,
    n_gen,
    target_name,
    mode: str,
    n_runs=5,
    lambda_=20,
    omega=1.96,
    file_tag: str | None = None,
):
    os.makedirs("results", exist_ok=True)
    all_runs = []

    mode_norm = mode.strip().lower()
    if mode_norm in {"kriging_mean", "mean"}:
        criterion: Criterion = "mean"
        file_prefix = "sms_emoa_kriging_mean"
        label = "SMS-EMOA + Kriging (MEAN)"
    elif mode_norm in {"kriging_lb", "lb", "lower_bound"}:
        criterion = "lb"
        file_prefix = "sms_emoa_kriging_lb"
        label = "SMS-EMOA + Kriging (LB)"
    else:
        raise ValueError("mode must be one of: kriging_mean/mean, kriging_lb/lb")

    for run_id in range(n_runs):
        print(f"\n=== Run {run_id + 1}/{n_runs} ({label}) ===")
        result = run_sms_emoa_with_kriging(
            df=df,
            cs=cs,
            pop_size=pop_size,
            n_gen=n_gen,
            target_name=target_name,
            criterion=criterion,
            lambda_=lambda_,
            omega=omega,
            seed=run_id,
        )
        suffix = "" if not file_tag else f"_{file_tag}"
        file_path = f"results/{file_prefix}{suffix}_run{run_id + 1}.csv"
        result.to_csv(file_path, index=False)
        print(f"[SAVED] {file_path}")
        all_runs.append(result)

    return all_runs
