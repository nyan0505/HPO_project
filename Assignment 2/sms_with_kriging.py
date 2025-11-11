import pandas as pd
import numpy as np
import openturns as ot
import math
import os
from util import (
    _config_to_vector, _clip_vector, _evaluate_config, _evaluate_vector,
    _create_child_vector, _approximate_delta_s, _reduce_population
)


# Build a Kriging surrogate model from training data (X, Y)
def build_kriging_model(X_train, Y_train):
    dimension = len(X_train[0])
    X = ot.Sample([ot.Point(x) for x in X_train])
    Y = ot.Sample([ot.Point([y]) for y in Y_train])

    # Use constant basis function and squared exponential kernel
    basis = ot.ConstantBasisFactory(dimension).build()
    covarianceModel = ot.SquaredExponential([0.1]*dimension, [1.0])

    algo = ot.KrigingAlgorithm(X, Y, covarianceModel, basis)
    algo.run()

    return algo.getResult()


# Run a single SMS-EMOA iteration using Kriging surrogate models
def run_sms_emoa_with_kriging(df: pd.DataFrame, cs, pop_size: int, n_gen: int,
                               target_name: str, criterion: str = "kriging_mean",
                               lambda_: int = 30, omega: float = 1.96) -> pd.DataFrame:
    results = []
    X_train, Y_train = [], []

    # Step 1: Initialize population with random configurations
    for _ in range(pop_size):
        config = cs.sample_configuration()
        config_dict = config.get_dictionary()
        vec = _clip_vector(_config_to_vector(config_dict, cs), cs)
        result = _evaluate_config(config, df, target_name)
        acc, runtime = result["accuracy"], result["runtime"]
        results.append({"config": config_dict, "accuracy": acc, "runtime": runtime})
        X_train.append(vec.tolist())
        Y_train.append([acc, runtime])

    # Step 2: Build initial Kriging models for accuracy and runtime
    acc_model = build_kriging_model(X_train, [y[0] for y in Y_train])
    time_model = build_kriging_model(X_train, [y[1] for y in Y_train])

    # Step 3: Evolutionary loop
    for gen in range(n_gen):
        # Select a parent configuration randomly
        parent = np.random.choice(results)

        # Generate lambda_ candidate child vectors
        candidates = [_clip_vector(_create_child_vector([parent], cs), cs) for _ in range(lambda_)]
        current_front = [[-r["accuracy"], r["runtime"]] for r in results]

        best_score, best_vector = -np.inf, None

        # Evaluate each candidate using surrogate model
        for x_vec in candidates:
            x_point = ot.Point(x_vec)

            # Predict accuracy and runtime
            y_pred_acc = acc_model.getMetaModel()(x_point)[0]
            y_pred_time = time_model.getMetaModel()(x_point)[0]

            # Estimate prediction variance
            acc_var = acc_model.getConditionalCovariance(x_point)[0, 0]
            time_var = time_model.getConditionalCovariance(x_point)[0, 0]

            # Choose surrogate-based infill criterion
            if criterion == "kriging_mean":
                surrogate_point = [-y_pred_acc, y_pred_time]
            elif criterion == "kriging_lb":
                lb_acc = y_pred_acc - omega * math.sqrt(max(acc_var, 0.0))
                lb_time = y_pred_time - omega * math.sqrt(max(time_var, 0.0))
                surrogate_point = [-lb_acc, lb_time]

            # Compute hypervolume contribution (delta s)
            delta_s_dict = _approximate_delta_s(current_front + [surrogate_point])
            delta_s = delta_s_dict.get(len(current_front), 0.0)

            # Select candidate with highest contribution
            if delta_s > best_score:
                best_score = delta_s
                best_vector = x_vec

        # Evaluate the selected candidate using the true objective
        acc, runtime, config_dict = _evaluate_vector(best_vector, cs, df, target_name)
        results.append({"config": config_dict, "accuracy": acc, "runtime": runtime})
        X_train.append(best_vector)
        Y_train.append([acc, runtime])

        # Re-train Kriging models with updated data
        acc_model = build_kriging_model(X_train, [y[0] for y in Y_train])
        time_model = build_kriging_model(X_train, [y[1] for y in Y_train])

        # Reduce the population using hypervolume contribution
        values_dict = {
            str(i): {"config": r["config"], "accuracy": r["accuracy"], "runtime": r["runtime"]}
            for i, r in enumerate(results)
        }
        reduced_dict = _reduce_population(values_dict)
        results = list(reduced_dict.values())

    return pd.DataFrame(results)


# Run the SMS-EMOA with Kriging for multiple independent runs
def run_multiple_sms_emoa_with_kriging(df, cs, pop_size, n_gen, target_name, mode, n_runs=5):
    all_runs = []
    os.makedirs("results", exist_ok=True)

    for run_id in range(n_runs):
        print(f"\n=== Run {run_id+1}/{n_runs} ({mode}) ===")

        # Run a single experiment with the specified infill criterion
        result = run_sms_emoa_with_kriging(df, cs, pop_size, n_gen, target_name, criterion=mode)

        # Save results to CSV
        file_path = f"results/{mode}_run{run_id+1}.csv"
        result.to_csv(file_path, index=False)
        print(f"✅ Saved: {file_path}")

        all_runs.append(result)

    return all_runs
