from ConfigSpace import (
    ConfigurationSpace, CategoricalHyperparameter, UniformFloatHyperparameter,
    UniformIntegerHyperparameter, EqualsCondition, AndConjunction,
    ForbiddenAndConjunction, ForbiddenEqualsClause
)


def build_lean_configspace():
    cs = ConfigurationSpace()

    # Main selector
    learner = CategoricalHyperparameter("learner", ["xgboost", "ranger", "glmnet", "svc"])
    cs.add_hyperparameter(learner)

    # --- XGBoost ---
    learning_rate = UniformFloatHyperparameter("learning_rate", 0.01, 0.3)
    max_depth = UniformIntegerHyperparameter("max_depth", 3, 10)
    subsample = UniformFloatHyperparameter("subsample", 0.5, 1.0)
    reg_alpha = UniformFloatHyperparameter("reg_alpha", 0.0, 1.0)
    reg_lambda = UniformFloatHyperparameter("reg_lambda", 0.0, 1.0)
    cs.add_hyperparameters([learning_rate, max_depth, subsample, reg_alpha, reg_lambda])
    cs.add_conditions([EqualsCondition(h, learner, "xgboost") for h in [learning_rate, max_depth, subsample, reg_alpha, reg_lambda]])

    # --- Random Forest (ranger) ---
    n_estimators = UniformIntegerHyperparameter("n_estimators", 10, 500)
    rf_max_depth = UniformIntegerHyperparameter("rf_max_depth", 2, 20)
    min_samples_split = UniformIntegerHyperparameter("min_samples_split", 2, 20)
    max_features = UniformFloatHyperparameter("max_features", 0.1, 1.0)
    cs.add_hyperparameters([n_estimators, rf_max_depth, min_samples_split, max_features])
    cs.add_conditions([EqualsCondition(h, learner, "ranger") for h in [n_estimators, rf_max_depth, min_samples_split, max_features]])

    # --- Logistic Regression (glmnet) ---
    C_glm = UniformFloatHyperparameter("C_glm", 1e-2, 100, log=True)
    penalty = CategoricalHyperparameter("penalty", ["l1", "l2", "elasticnet"])
    solver = CategoricalHyperparameter("solver", ["saga", "liblinear", "lbfgs", "newton-cg", "sag"])
    l1_ratio = UniformFloatHyperparameter("l1_ratio", 0.0, 1.0)
    max_iteration = UniformIntegerHyperparameter("max_iteration", 1, 2000)
    cs.add_hyperparameters([C_glm, penalty, solver, l1_ratio, max_iteration])
    cs.add_conditions([
        EqualsCondition(C_glm, learner, "glmnet"),
        EqualsCondition(penalty, learner, "glmnet"),
        EqualsCondition(solver, learner, "glmnet"),
        EqualsCondition(max_iteration, learner, "glmnet"),
        AndConjunction(
            EqualsCondition(l1_ratio, learner, "glmnet"),
            EqualsCondition(l1_ratio, penalty, "elasticnet")
        )
    ])
    forbidden = [
        ("l1", "lbfgs"), ("l1", "newton-cg"), ("l1", "sag"),
        ("elasticnet", "lbfgs"), ("elasticnet", "newton-cg"),
        ("elasticnet", "sag"), ("elasticnet", "liblinear")
    ]
    for p, s in forbidden:
        cs.add_forbidden_clause(ForbiddenAndConjunction(
            ForbiddenEqualsClause(penalty, p),
            ForbiddenEqualsClause(solver, s)
        ))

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




