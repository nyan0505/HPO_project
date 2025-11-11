
from sklearn.svm import SVC
import openml
from util import _evaluate_vector, _create_child_vector, _evaluate_config


from ConfigSpace import (
    ConfigurationSpace, CategoricalHyperparameter, UniformFloatHyperparameter,
    UniformIntegerHyperparameter, EqualsCondition, AndConjunction,
    ForbiddenAndConjunction, ForbiddenEqualsClause
)


def build_lean_configspace():
    cs = ConfigurationSpace()

    # Main selector
    learner = CategoricalHyperparameter("learner", ["svc"])
    cs.add_hyperparameter(learner)

    # --- SVC (Support Vector Machine) ---
    svc_C = UniformFloatHyperparameter("svc_C", 1e-3, 100, log=True)
    svc_kernel = CategoricalHyperparameter("svc_kernel", ["linear", "rbf", "poly", "sigmoid"])
    svc_gamma = UniformFloatHyperparameter("svc_gamma", 1e-4, 1, log=True)
    cs.add_hyperparameters([svc_C, svc_kernel, svc_gamma])
    cs.add_conditions([
        EqualsCondition(svc_C, learner, "svc"),
        EqualsCondition(svc_kernel, learner, "svc"),
        EqualsCondition(svc_gamma, learner, "svc")
    ])

    return cs







dataset = openml.datasets.get_dataset(1471)
df, _, _, _ = dataset.get_data()
target_name = dataset.default_target_attribute
df = df.sample(frac=0.2, random_state=42)
cs = build_lean_configspace()
results = []
for i in range (1,5):
    config = cs.sample_configuration()
    config_dict = config.get_dictionary()
    result = _evaluate_config(config, df, target_name)
    results.append({
        "config": config_dict,
        "accuracy": result.get("accuracy", 0.0),
        "runtime": result.get("runtime", 1.0)
    })


for i in range (1,50):
    child_vec = _create_child_vector(results, cs)
    acc, runtime, config_dict = _evaluate_vector(child_vec, cs, df, target_name)

    results.append({
        "config": config_dict,
        "accuracy": acc,
        "runtime": runtime
    })


