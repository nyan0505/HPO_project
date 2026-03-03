# Assignment 2: Multi-Objective HPO with SMS-EMOA and Kriging

## Objective

The goal of Assignment 2 is to solve a multi-objective optimization problem for HPO by balancing:

- maximize `accuracy`
- minimize `runtime`

The assignment focuses on SMS-EMOA and surrogate-assisted variants inspired by the paper setup.

## Brief: What is SMS-EMOA?

`SMS-EMOA` (S-Metric Selection Evolutionary Multi-Objective Algorithm) is a steady-state multi-objective evolutionary algorithm.

- It maintains a population of candidate solutions and evaluates them on multiple objectives.
- It uses non-dominance and hypervolume contribution to decide which solution to remove when the population exceeds its size limit.
- In this assignment, the objectives are to maximize `accuracy` and minimize `runtime`, so SMS-EMOA searches for a good Pareto front instead of a single best point.

## What I Implemented

- Baseline `SMS-EMOA` implementation and repeated-run execution.
- Surrogate-assisted SMS-EMOA variants in `sms_with_kriging.py`:
  - `Kriging-MEAN`
  - `Kriging-LB` (lower-bound style criterion with `lambda` and `omega` settings)
- Parameter sweep support:
  - `lambda` grid: 10, 20, 30
  - `omega` grid (for LB): 1.0, 1.96, 2.5
- Robust run orchestration in `main.py` with configurable environment variables:
  - `POP_SIZE`, `N_GEN`, `N_RUNS`, `DATA_FRAC`
- Summary generation across all runs/settings:
  - `results/sms_emoa_comparison_summary.csv`
- Result analysis notebooks:
  - `compare.ipynb`
  - `Results.ipynb` (Pareto front plots and algorithm-level comparisons)

## Main Files

- `main.py` — full experiment orchestration and summary export.
- `sms_emoa.py` — baseline SMS-EMOA.
- `sms_with_kriging.py` — Kriging-MEAN and Kriging-LB variants.
- `build_configspace.py` — lean configuration space construction.
- `util.py` — evaluation and utility logic.
- `results/` — per-run CSV outputs and summary table.

## How to Run

From `Assignment 2`:

```bash
python main.py
```

Optional runtime control via environment variables (example):

```bash
set POP_SIZE=30
set N_GEN=300
set N_RUNS=3
set DATA_FRAC=0.2
python main.py
```

## Notes

- The final comparison is multi-objective; a single scalar average can hide trade-offs.
- For fair algorithm-level comparison, account for unequal numbers of settings across variants.
