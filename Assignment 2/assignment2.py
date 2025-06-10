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

    # 학습 시간 측정
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    end_time = time.perf_counter()

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    runtime = end_time - start_time

    return {
        "accuracy": round(acc, 2),
        "runtime": round(runtime, 2)
    }
