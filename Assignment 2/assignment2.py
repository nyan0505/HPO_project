import time
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import pandas as pd
from scipy.io import arff
import numpy as np
from sklearn.preprocessing import StandardScaler
from ConfigSpace import (
    ConfigurationSpace, CategoricalHyperparameter, UniformFloatHyperparameter,
    UniformIntegerHyperparameter, EqualsCondition, OrConjunction, Configuration
)



def build_lean_configspace():
    cs = ConfigurationSpace()

    # 공통 learner
    learner = CategoricalHyperparameter("learner", ["svm", "xgboost", "ranger", "glmnet"])
    cs.add_hyperparameter(learner)

    # SVM
    C_svm = UniformFloatHyperparameter("C_svm", 1e-3, 100, log=True)
    kernel = CategoricalHyperparameter("kernel", ["linear", "poly", "rbf", "sigmoid"])
    gamma = UniformFloatHyperparameter("gamma", 1e-4, 10, log=True)
    degree = UniformIntegerHyperparameter("degree", 2, 5)
    coef0 = UniformFloatHyperparameter("coef0", -1.0, 1.0)
    cs.add_hyperparameters([C_svm, kernel, gamma, degree, coef0])

    cs.add_conditions([
        EqualsCondition(C_svm, learner, "svm"),
        EqualsCondition(kernel, learner, "svm"),
        EqualsCondition(gamma, learner, "svm"),
        OrConjunction(
            EqualsCondition(degree, kernel, "poly"),
            EqualsCondition(degree, kernel, "sigmoid"),
            EqualsCondition(degree, kernel, "rbf")
        )
    ])

    # XGBoost
    learning_rate = UniformFloatHyperparameter("learning_rate", 0.01, 0.3)
    max_depth = UniformIntegerHyperparameter("max_depth", 3, 10)
    subsample = UniformFloatHyperparameter("subsample", 0.5, 1.0)
    reg_alpha = UniformFloatHyperparameter("reg_alpha", 0.0, 1.0)
    reg_lambda = UniformFloatHyperparameter("reg_lambda", 0.0, 1.0)
    cs.add_hyperparameters([learning_rate, max_depth, subsample, reg_alpha, reg_lambda])

    cs.add_conditions([
        EqualsCondition(learning_rate, learner, "xgboost"),
        EqualsCondition(max_depth, learner, "xgboost"),
        EqualsCondition(subsample, learner, "xgboost"),
        EqualsCondition(reg_alpha, learner, "xgboost"),
        EqualsCondition(reg_lambda, learner, "xgboost"),
    ])

    # Random Forest (ranger)
    n_estimators = UniformIntegerHyperparameter("n_estimators", 10, 500)
    rf_max_depth = UniformIntegerHyperparameter("rf_max_depth", 2, 20)
    min_samples_split = UniformIntegerHyperparameter("min_samples_split", 2, 20)
    max_features = UniformFloatHyperparameter("max_features", 0.1, 1.0)
    cs.add_hyperparameters([n_estimators, rf_max_depth, min_samples_split, max_features])

    cs.add_conditions([
        EqualsCondition(n_estimators, learner, "ranger"),
        EqualsCondition(rf_max_depth, learner, "ranger"),
        EqualsCondition(min_samples_split, learner, "ranger"),
        EqualsCondition(max_features, learner, "ranger"),
    ])

    # GLMNet (Logistic Regression)
    C_glm = UniformFloatHyperparameter("C_glm", 1e-3, 100, log=True)
    penalty = CategoricalHyperparameter("penalty", ["l1", "l2", "elasticnet"])
    solver = CategoricalHyperparameter("solver", ["saga", "liblinear", "lbfgs", "newton-cg", "sag"])
    l1_ratio = UniformFloatHyperparameter("l1_ratio", 0.0, 1.0)

    cs.add_hyperparameters([C_glm, penalty, solver, l1_ratio])

    cs.add_conditions([
        EqualsCondition(C_glm, learner, "glmnet"),
        EqualsCondition(penalty, learner, "glmnet"),
        EqualsCondition(solver, learner, "glmnet"),

        # l1_ratio only used for elasticnet
        EqualsCondition(l1_ratio, penalty, "elasticnet"),

        # penalty == "elasticnet" → solver must be "saga"

        # solver == "liblinear" → penalty ∈ {l1, l2} (implicit: no elasticnet)
        # We do not need to explicitly forbid elasticnet for liblinear, because we only allow solver == "saga" when penalty == "elasticnet"
    ])
    return cs

def evaluate(config, df):
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    import time

    learner = config["learner"]

    # 결측값 제거
    df = df.dropna()

    # 타겟과 피처 분리
    X = df.drop("class", axis=1)
    y = LabelEncoder().fit_transform(df["class"])

    # 수치형 정규화
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns
    scaler = StandardScaler()
    X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

    # 범주형 인코딩
    X = pd.get_dummies(X)

    # 훈련/테스트 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 모델 생성
    if learner == "svm":
        model = SVC(
            C=config['C_svm'],
            kernel=config["kernel"],
            gamma=config["gamma"],
            degree=config["degree"],
            coef0=config["coef0"],
            probability=True
        )

    elif learner == "xgboost":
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
        penalty = config["penalty"]
        solver = config["solver"]
        l1_ratio = config["l1_ratio"] if penalty == "elasticnet" else None
        model = LogisticRegression(
            C=config["C_glm"],
            penalty=penalty,
            solver=solver,
            l1_ratio=l1_ratio,
            max_iter=1000,
        )
    else:
        raise ValueError(f"Unknown learner: {learner}")

    # 학습 시간 측정 시작
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    end_time = time.perf_counter()

    # 예측 및 정확도 계산
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    runtime = end_time - start_time  # seconds

    return {
        "accuracy": acc,
        "runtime": runtime
    }


file_path = r"C:\Users\USER\Desktop\RWTH-Lab-HPO\Assignment 2\phpMawTba.arff"

# ARFF 파일 읽기
arff_file= arff.loadarff(file_path)

# Pandas DataFrame으로 변환
df = pd.DataFrame(arff_file[0])
for col in df.select_dtypes([object]).columns:
    df[col] = df[col].str.decode("utf-8")

for i in range(10):
    cs = build_lean_configspace()
    config = cs.sample_configuration()

    # float를 소수점 2자리까지 반올림한 새 딕셔너리 생성
    new_config_dict = {
        k: round(v, 2) if isinstance(v, float) else v
        for k, v in config.get_dictionary().items()
    }

    # ConfigurationSpace와 반올림된 값으로 새 Configuration 생성
    config = Configuration(cs, values=new_config_dict)

    print("config:", new_config_dict)
    result = evaluate(config, df)
    print("Results:", result)