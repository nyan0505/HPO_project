import time
import random
import numpy as np
import pandas as pd

from typing import List

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier

from ConfigSpace import (
    ConfigurationSpace,
    Configuration,
    CategoricalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
    AndConjunction,
)

# Convert a configuration dictionary to a flat vector representation
def _config_to_vector(config_dict: dict, cs: ConfigurationSpace) -> np.ndarray:
    vector = []
    for hp in cs.get_hyperparameters():
        val = config_dict.get(hp.name, None)
        if val is None:
            vector.append(0.0)
        elif isinstance(hp, CategoricalHyperparameter):
            idx = hp.choices.index(val)
            vector.append(float(idx))
        else:
            vector.append(float(val))
    return np.array(vector)

# Clip and sanitize values in a vector according to ConfigSpace bounds
def _clip_vector(x: np.ndarray, cs: ConfigurationSpace) -> np.ndarray:
    new_x = x.copy()
    for i, hp in enumerate(cs.get_hyperparameters()):
        print(f"{i}: {hp.name}")
    for i, hp in enumerate(cs.get_hyperparameters()):
        val = x[i]

        if isinstance(hp, CategoricalHyperparameter):
            n_choices = len(hp.choices)
            idx = int(round(val))
            idx = int(np.clip(idx, 0, n_choices - 1))
            new_x[i] = idx

        elif isinstance(hp, UniformIntegerHyperparameter):
            if val < hp.lower or val > hp.upper:
                new_x[i] = random.randint(hp.lower, hp.upper)
            else:
                new_x[i] = int(round(val))

        elif isinstance(hp, UniformFloatHyperparameter):
            if hp.log:
                if val <= 0 or val > 1:
                    new_val = random.uniform(0, 1)
                else:
                    new_val = val
                new_val = np.clip(new_val, hp.lower, hp.upper)
                new_x[i] = float(new_val)
            else:
                if val < hp.lower or val > hp.upper:
                    new_val = random.uniform(hp.lower, hp.upper)
                else:
                    new_val = val
                new_x[i] = float(new_val)

    return new_x

# Evaluate a single configuration by training and testing the corresponding model
def _evaluate_config(config, df, target_name):
    learner = config["learner"]
    df = df.dropna()

    X = df.drop(target_name, axis=1)
    y = LabelEncoder().fit_transform(df[target_name])

    # Normalize numerical features
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns
    X[numeric_cols] = StandardScaler().fit_transform(X[numeric_cols])
    X = pd.get_dummies(X)  # One-hot encode categorical features

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Instantiate and train the model based on selected learner
    if learner == "xgboost":
        model = XGBClassifier(
            learning_rate=config["learning_rate"],
            max_depth=config["max_depth"],
            subsample=config["subsample"],
            reg_alpha=config["reg_alpha"],
            reg_lambda=config["reg_lambda"],
            use_label_encoder=False,
            eval_metric="logloss",
            verbosity=0,
        )

    elif learner == "ranger":
        model = RandomForestClassifier(
            n_estimators=config["n_estimators"],
            max_depth=config["rf_max_depth"],
            min_samples_split=config["min_samples_split"],
            max_features=config["max_features"],
        )

    elif learner == "glmnet":
        glm_params = {
            "C": config["C_glm"],
            "penalty": config["penalty"],
            "solver": config["solver"],
            "max_iter": config["max_iteration"],
        }
        if config["penalty"] == "elasticnet":
            glm_params["l1_ratio"] = config["l1_ratio"]
        model = LogisticRegression(**glm_params)

    elif learner == "svc":
        model = SVC(
            C=config["svc_C"],
            kernel=config["svc_kernel"],
            gamma=config["svc_gamma"],
        )

    else:
        raise ValueError(f"Unknown learner: {learner}")

    # Measure training time
    start = time.perf_counter()
    model.fit(X_train, y_train)
    runtime = time.perf_counter() - start

    acc = accuracy_score(y_test, model.predict(X_test))

    return {"accuracy": round(acc, 3), "runtime": round(runtime, 3)}

# Evaluate a vector by transforming it into a valid configuration and calling _evaluate_config
def _evaluate_vector(x, cs, df, target_name):
    hp_list = cs.get_hyperparameters()
    config_dict = {}

    for i, hp in enumerate(hp_list):
        raw_val = float(x[i])

        if isinstance(hp, CategoricalHyperparameter):
            idx = int(np.clip(int(round(raw_val)), 0, len(hp.choices) - 1))
            config_dict[hp.name] = hp.choices[idx]
        elif isinstance(hp, UniformIntegerHyperparameter):
            config_dict[hp.name] = int(np.clip(int(round(raw_val)), hp.lower, hp.upper))
        elif isinstance(hp, UniformFloatHyperparameter):
            clipped = float(np.clip(raw_val, hp.lower, hp.upper))
            if hp.log and clipped <= 0:
                clipped = float(hp.lower)
            config_dict[hp.name] = clipped

    learner_value = config_dict.get("learner", "xgboost")
    active_params = {"learner": learner_value}

    for cond in cs.get_conditions():
        if isinstance(cond, AndConjunction):
            if cond.evaluate(config_dict):
                for subcond in cond.components:
                    child_name = subcond.child.name
                    if child_name in config_dict:
                        active_params[child_name] = config_dict[child_name]
        else:
            child_name = cond.child.name
            if cond.evaluate(config_dict) and child_name in config_dict:
                active_params[child_name] = config_dict[child_name]

    try:
        config = Configuration(cs, values=active_params)
    except ValueError:
        config = cs.sample_configuration()

    result = _evaluate_config(config, df, target_name)

    acc = result.get("accuracy", 0.0)
    runtime = result.get("runtime", 1.0)

    return acc, runtime, config.get_dictionary()

# Create a child vector via SBX crossover or polynomial mutation
def _create_child_vector(values: List[dict], cs: ConfigurationSpace):
    parent1 = random.choice(values)
    parent2 = random.choice(values)

    vec1 = _config_to_vector(parent1["config"], cs)
    vec2 = _config_to_vector(parent2["config"], cs)

    if random.random() < 0.5:
        # Simulated Binary Crossover (SBX)
        eta = 15
        child_vec = np.empty_like(vec1)
        for i in range(len(vec1)):
            u = random.random()
            if u <= 0.5:
                beta = (2 * u) ** (1 / (eta + 1))
            else:
                beta = (1 / (2 * (1 - u))) ** (1 / (eta + 1))
            child_vec[i] = 0.5 * ((1 + beta) * vec1[i] + (1 - beta) * vec2[i])
    else:
        # Polynomial Mutation
        eta = 20
        mutation_prob = 1.0 / len(vec1)
        child_vec = vec1.copy()
        for i in range(len(child_vec)):
            if random.random() < mutation_prob:
                u = random.random()
                delta = (2 * u) ** (1 / (eta + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta + 1))
                child_vec[i] += delta

    child_vec = _clip_vector(child_vec, cs)
    return child_vec

# Remove the worst individual (least ∆S) from the last Pareto front
def _reduce_population(values: dict,
                      maximize_keys=["accuracy"], minimize_keys=["runtime"]):
    points = []
    configs = list(values.keys())

    # Convert to a list of minimization objectives
    for key in configs:
        acc = values[key][maximize_keys[0]]
        runtime = values[key][minimize_keys[0]]
        points.append([-acc, runtime])  # Maximize accuracy → minimize -accuracy

    # Identify all Pareto fronts
    fronts = _compute_pareto_fronts(points)
    worst_front = fronts[-1]

    # Random removal if front is too small
    if len(worst_front) <= 2:
        to_remove = random.choice(worst_front)
        del values[configs[to_remove]]
        return values

    # Calculate hypervolume contributions
    front_points = [points[i] for i in worst_front]
    delta_s_dict = _approximate_delta_s(front_points)

    # Map back to global indices
    global_delta_s = {
        worst_front[i]: delta for i, delta in delta_s_dict.items()
    }

    # Remove the point with lowest contribution
    to_remove = min(global_delta_s, key=global_delta_s.get)
    del values[configs[to_remove]]

    return values

# Compute non-dominated fronts using fast sorting
def _compute_pareto_fronts(points):
    n = len(points)
    domination_counts = [0] * n
    dominated = [set() for _ in range(n)]
    fronts = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if _dominates(points[i], points[j]):
                dominated[i].add(j)
            elif _dominates(points[j], points[i]):
                domination_counts[i] += 1
        if domination_counts[i] == 0:
            fronts[0].append(i)

    # Iteratively build further fronts
    while fronts[-1]:
        next_front = []
        for i in fronts[-1]:
            for j in dominated[i]:
                domination_counts[j] -= 1
                if domination_counts[j] == 0:
                    next_front.append(j)
        fronts.append(next_front)

    return [f for f in fronts if f]  # Remove empty final front

# Check Pareto dominance between two points (assuming minimization)
def _dominates(p1, p2):
    return all(x <= y for x, y in zip(p1, p2)) and any(x < y for x, y in zip(p1, p2))

# Approximate the hypervolume contribution (∆S) of each point
def _approximate_delta_s(points: list[np.ndarray]) -> dict:
    sorted_points = sorted(enumerate(points), key=lambda x: x[1][0])
    indices, objs = zip(*sorted_points)

    delta_s = {}
    for i in range(len(objs)):
        if i == 0:
            width = objs[i + 1][0] - objs[i][0]
            height = float("inf")
        elif i == len(objs) - 1:
            width = float("inf")
            height = objs[i - 1][1] - objs[i][1]
        else:
            width = objs[i + 1][0] - objs[i][0]
            height = objs[i - 1][1] - objs[i][1]

        delta_s[indices[i]] = max(width * height, 0)

    return delta_s
