# Assignment 1: Hyperparameter Optimization on YAHPO Benchmarks

## Objective

The goal of Assignment 1 is to compare multiple hyperparameter optimization (HPO) strategies under a fixed evaluation budget on YAHPO benchmark scenarios.

## What I Implemented

- Unified experiment pipeline in `src/experiments/experiment.py`.
- Local YAHPO data path configuration using `Assignment 1/_data`.
- End-to-end execution for two benchmark scenarios:
  - `nb301` (instance: `cifar10`, fidelity: `epoch`, metric: `val_accuracy`)
  - `rbv2_xgboost` (instance: `16`, fidelity: `trainsize`, metric: `acc`)
- Integrated and executed four HPO algorithms:
  - `RandomSearch`
  - `BayesianOptimisation`
  - `GridSearch`
  - `SuccessiveHalving`
- Reproducible multi-run setup:
  - 3 runs for stochastic optimizers
  - 1 run for `GridSearch`
- CSV result export for each run in `Assignment 1/results`.

## Main Files

- `src/experiments/experiment.py` — experiment orchestration and result writing.
- `src/algorithms/random_search.py`
- `src/algorithms/bayesian_optimisation.py`
- `src/algorithms/grid_search.py`
- `src/algorithms/successive_halving.py`
- `Result.ipynb` — analysis/visualization notebook.

## Output

- Per-run result CSV files in `results/` with evaluated configurations and target metric values.

## How to Run

From the repository root:

```bash
python -m src.experiments.experiment
```

Or from `Assignment 1` with the project environment Python executable.

## Notes

- Different scenarios use different fidelity and metric definitions, so comparisons should be done carefully (per scenario and with consistent interpretation of budget usage).
