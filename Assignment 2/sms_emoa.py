import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from ConfigSpace import (
    CategoricalHyperparameter,
    Configuration,
    Constant,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

from util import _evaluate_vector


@dataclass
class Individual:
    vector: np.ndarray
    config: dict[str, Any]
    accuracy: float
    runtime: float

    @property
    def objectives(self) -> tuple[float, float]:
        # Paper assumes minimization objectives.
        # We maximize accuracy, so we minimize -accuracy.
        return (-float(self.accuracy), float(self.runtime))


def _config_to_vector(config_dict: dict[str, Any], cs) -> np.ndarray:
    vector = []
    for hp in cs.get_hyperparameters():
        value = config_dict.get(hp.name)
        if isinstance(hp, CategoricalHyperparameter):
            if value is None:
                vector.append(0.0)
            else:
                vector.append(float(hp.choices.index(value)))
        elif isinstance(hp, (UniformIntegerHyperparameter, UniformFloatHyperparameter)):
            if value is None:
                vector.append(float(hp.lower))
            else:
                vector.append(float(value))
        elif isinstance(hp, Constant):
            vector.append(float(hp.value))
        else:
            vector.append(0.0)
    return np.asarray(vector, dtype=float)


def _bounds_for_hp(hp) -> tuple[float, float]:
    if isinstance(hp, CategoricalHyperparameter):
        return 0.0, float(len(hp.choices) - 1)
    if isinstance(hp, UniformIntegerHyperparameter):
        return float(hp.lower), float(hp.upper)
    if isinstance(hp, UniformFloatHyperparameter):
        return float(hp.lower), float(hp.upper)
    if isinstance(hp, Constant):
        return float(hp.value), float(hp.value)
    return 0.0, 1.0


def _clip_vector_to_cs(x: np.ndarray, cs) -> np.ndarray:
    clipped = np.asarray(x, dtype=float).copy()
    for idx, hp in enumerate(cs.get_hyperparameters()):
        low, high = _bounds_for_hp(hp)
        if isinstance(hp, CategoricalHyperparameter):
            clipped[idx] = float(np.clip(int(round(clipped[idx])), int(low), int(high)))
        elif isinstance(hp, UniformIntegerHyperparameter):
            clipped[idx] = float(np.clip(int(round(clipped[idx])), int(low), int(high)))
        elif isinstance(hp, UniformFloatHyperparameter):
            clipped[idx] = float(np.clip(clipped[idx], low, high))
        elif isinstance(hp, Constant):
            clipped[idx] = low
    return clipped


def _dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def _fast_non_dominated_sort(points: list[tuple[float, float]]) -> list[list[int]]:
    size = len(points)
    dominates_set = [set() for _ in range(size)]
    dominated_count = [0] * size
    fronts: list[list[int]] = [[]]

    for i in range(size):
        for j in range(size):
            if i == j:
                continue
            if _dominates(points[i], points[j]):
                dominates_set[i].add(j)
            elif _dominates(points[j], points[i]):
                dominated_count[i] += 1
        if dominated_count[i] == 0:
            fronts[0].append(i)

    current = 0
    while current < len(fronts) and fronts[current]:
        next_front: list[int] = []
        for i in fronts[current]:
            for j in dominates_set[i]:
                dominated_count[j] -= 1
                if dominated_count[j] == 0:
                    next_front.append(j)
        if next_front:
            fronts.append(next_front)
        current += 1

    return fronts


def _compute_ranks(fronts: list[list[int]], pop_size: int) -> list[int]:
    ranks = [0] * pop_size
    for rank, front in enumerate(fronts):
        for idx in front:
            ranks[idx] = rank
    return ranks


def _binary_tournament_selection(ranks: list[int], rng: np.random.Generator) -> int:
    i, j = rng.integers(0, len(ranks), size=2)
    if ranks[i] < ranks[j]:
        return int(i)
    if ranks[j] < ranks[i]:
        return int(j)
    return int(i if rng.random() < 0.5 else j)


def _sbx_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    cs,
    rng: np.random.Generator,
    eta_c: float = 15.0,
) -> np.ndarray:
    child = np.empty_like(p1)
    for i, hp in enumerate(cs.get_hyperparameters()):
        low, high = _bounds_for_hp(hp)
        if high <= low:
            child[i] = low
            continue

        u = rng.random()
        beta = (2.0 * u) ** (1.0 / (eta_c + 1.0)) if u <= 0.5 else (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta_c + 1.0))
        child[i] = 0.5 * ((1.0 + beta) * p1[i] + (1.0 - beta) * p2[i])
    return _clip_vector_to_cs(child, cs)


def _polynomial_mutation(
    x: np.ndarray,
    cs,
    rng: np.random.Generator,
    eta_m: float = 20.0,
    p_mut: float | None = None,
) -> np.ndarray:
    mutated = x.copy()
    dim = len(mutated)
    mutation_prob = (1.0 / dim) if p_mut is None else p_mut

    for i, hp in enumerate(cs.get_hyperparameters()):
        if rng.random() > mutation_prob:
            continue

        low, high = _bounds_for_hp(hp)
        if high <= low:
            mutated[i] = low
            continue

        u = rng.random()
        delta = (2.0 * u) ** (1.0 / (eta_m + 1.0)) - 1.0 if u < 0.5 else 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta_m + 1.0))
        mutated[i] = mutated[i] + delta * (high - low)

    return _clip_vector_to_cs(mutated, cs)


def _evaluate_individual(vector: np.ndarray, cs, df: pd.DataFrame, target_name: str) -> Individual:
    acc, runtime, config_dict = _evaluate_vector(vector, cs, df, target_name)
    return Individual(
        vector=np.asarray(vector, dtype=float),
        config=config_dict,
        accuracy=float(acc),
        runtime=float(runtime),
    )


def _hypervolume_2d(points: list[tuple[float, float]], ref: tuple[float, float]) -> float:
    # Assumes minimization and computes dominated area up to reference point.
    if not points:
        return 0.0

    sorted_points = sorted(points, key=lambda p: (p[0], p[1]))
    hv = 0.0
    current_f2 = ref[1]

    for f1, f2 in sorted_points:
        if f2 >= current_f2:
            continue
        width = max(ref[0] - f1, 0.0)
        height = max(current_f2 - f2, 0.0)
        hv += width * height
        current_f2 = f2

    return float(hv)


def _least_hv_contributor(front_indices: list[int], population: list[Individual]) -> int:
    front_points = [population[i].objectives for i in front_indices]
    max_f1 = max(p[0] for p in front_points)
    max_f2 = max(p[1] for p in front_points)
    ref = (max_f1 + 1.0, max_f2 + 1.0)

    hv_full = _hypervolume_2d(front_points, ref)
    contributions: dict[int, float] = {}

    for local_i, global_idx in enumerate(front_indices):
        reduced = front_points[:local_i] + front_points[local_i + 1 :]
        hv_reduced = _hypervolume_2d(reduced, ref)
        contributions[global_idx] = hv_full - hv_reduced

    return min(contributions, key=contributions.get)


def _reduce_one(population: list[Individual]) -> list[Individual]:
    objectives = [ind.objectives for ind in population]
    fronts = _fast_non_dominated_sort(objectives)
    worst_front = fronts[-1]

    if len(worst_front) == 1:
        remove_idx = worst_front[0]
    else:
        remove_idx = _least_hv_contributor(worst_front, population)

    return [ind for idx, ind in enumerate(population) if idx != remove_idx]


def run_sms_emoa(
    df: pd.DataFrame,
    cs,
    pop_size: int,
    n_gen: int,
    target_name: str,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    population: list[Individual] = []
    for _ in range(pop_size):
        cfg = cs.sample_configuration()
        cfg_vec = _clip_vector_to_cs(_config_to_vector(cfg.get_dictionary(), cs), cs)
        population.append(_evaluate_individual(cfg_vec, cs, df, target_name))

    # Steady-state (mu+1)-EMOA loop
    for _ in range(n_gen):
        fronts = _fast_non_dominated_sort([ind.objectives for ind in population])
        ranks = _compute_ranks(fronts, len(population))

        p1_idx = _binary_tournament_selection(ranks, rng)
        p2_idx = _binary_tournament_selection(ranks, rng)

        child = _sbx_crossover(population[p1_idx].vector, population[p2_idx].vector, cs, rng)
        child = _polynomial_mutation(child, cs, rng)
        child_individual = _evaluate_individual(child, cs, df, target_name)

        population.append(child_individual)
        population = _reduce_one(population)

    rows = [
        {
            "config": ind.config,
            "accuracy": round(ind.accuracy, 6),
            "runtime": round(ind.runtime, 6),
        }
        for ind in population
    ]
    return pd.DataFrame(rows)


def run_multiple_sms_emoa(df, cs, pop_size, n_gen, target_name, n_runs=5):
    os.makedirs("results", exist_ok=True)
    all_runs = []

    for run_id in range(n_runs):
        print(f"\n=== Run {run_id + 1}/{n_runs} (SMS-EMOA) ===")
        result = run_sms_emoa(
            df=df,
            cs=cs,
            pop_size=pop_size,
            n_gen=n_gen,
            target_name=target_name,
            seed=run_id,
        )
        file_path = f"results/sms_emoa_run{run_id + 1}.csv"
        result.to_csv(file_path, index=False)
        print(f"[SAVED] {file_path}")
        all_runs.append(result)

    return all_runs
