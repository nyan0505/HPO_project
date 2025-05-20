import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from ConfigSpace import ConfigurationSpace, Configuration
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
    Constant,
    Hyperparameter
)
from hpo_algorithm import HPOAlgorithm

class BayesianOptimisation(HPOAlgorithm):
    def __init__(self, configspace: ConfigurationSpace, fidelity_param: str, metric: str):
        """
        Initialize the Bayesian Optimization algorithm.

        Args:
            configspace (ConfigurationSpace): The search space for hyperparameters.
            fidelity_param (str): The name of the fidelity parameter (e.g., epoch, dataset fraction).
            metric (str): The optimization objective (e.g., 'accuracy' or 'loss').
        """
        self.configspace = configspace
        self.fidelity_param = fidelity_param
        self.metric = metric

        self.hp_dict = {hp.name: hp for hp in configspace.get_hyperparameters()}
        self.hp_names_in_order = [hp.name for hp in configspace.get_hyperparameters()]
        self.fidelity_hp = self.hp_dict[fidelity_param]

        self.x = []  # List of configuration vectors
        self.y = []  # List of corresponding objective values
        self.gp = GaussianProcessRegressor(alpha=1e-4, normalize_y=True)  # GP model for surrogate

        self.n_init = 10  # Number of initial random samples

    def _expected_improvement(self, mu, sigma, y_best, xi=0.1, eps=1e-6):
        """
        Compute the Expected Improvement (EI) acquisition function.

        Args:
            mu (float): GP-predicted mean.
            sigma (float): GP-predicted standard deviation.
            y_best (float): Best observed (normalized) value so far.
            xi (float): Exploration-exploitation trade-off parameter.
            eps (float): Small value to avoid division by zero.

        Returns:
            float: Expected Improvement value.
        """
        if sigma < eps:
            return 0.0
        z = (mu - y_best - xi) / sigma
        from scipy.stats import norm
        return (mu - y_best - xi) * norm.cdf(z) + sigma * norm.pdf(z)
    
    def ask(self) -> tuple[dict, float]:
        """
        Suggest the next configuration to evaluate.

        Returns:
            tuple:
                - config (dict): Suggested configuration.
                - budget (float): Budget (fixed at 5 in this implementation).
        """
        # --- Initial random sampling phase
        if len(self.x) < self.n_init:
            print(f"[Init phase] Sampling random config ({len(self.x)+1}/{self.n_init})")
            return self._sample_random_config(), 1

        # --- Prepare training data
        X = np.array([self._config_to_vector(cfg) for cfg in self.x])
        y = np.array(self.y)

        # --- Normalize target values
                # --- Normalize target values
        self.y_mean = np.mean(y)
        self.y_std = np.std(y) + 1e-8
        y_normalized = (y - self.y_mean) / self.y_std

        print(f"\n[Normalization] y_mean: {self.y_mean:.6f}, y_std: {self.y_std:.6f}")
        print(f"[Normalization] Last 5 y (raw): {y[-5:]}")
        print(f"[Normalization] Last 5 y (norm): {y_normalized[-5:]}")
        print(f"[Normalization] Norm min: {np.min(y_normalized):.4f}, max: {np.max(y_normalized):.4f}, mean: {np.mean(y_normalized):.4f}")

        if np.std(y_normalized) < 1e-3:
            print("[Warning] Normalized y has very low variance. GP predictions may be unstable.")

        # --- Train the Gaussian Process surrogate model
        self.gp = GaussianProcessRegressor(alpha=1e-4)
        self.gp.fit(X, y_normalized)

        # --- Evaluate GP fit on training data
        y_pred, y_std = self.gp.predict(X, return_std=True)
        rmse = np.sqrt(np.mean((y_pred - y_normalized) ** 2))
        print(f"[GP Fit] Train RMSE: {rmse:.6f}")
        print(f"[GP Fit] Predicted mean range: [{np.min(y_pred):.4f}, {np.max(y_pred):.4f}]")
        print(f"[GP Fit] Average predictive std: {np.mean(y_std):.6f}, min: {np.min(y_std):.4f}, max: {np.max(y_std):.4f}")


        # --- Train the Gaussian Process surrogate model
        self.gp = GaussianProcessRegressor(alpha=1e-4)
        self.gp.fit(X, y_normalized)

        # --- Evaluate surrogate performance on training data
        y_pred, y_std = self.gp.predict(X, return_std=True)
        rmse = np.sqrt(np.mean((y_pred - y_normalized) ** 2))
        print(f"[GP Fit] Train RMSE (normalized): {rmse:.4f}")
        print(f"[GP Fit] Avg predictive std on train: {np.mean(y_std):.4f}")

        # --- Generate candidate configurations to evaluate EI on
        candidates = [self._sample_random_config() for _ in range(300)]
        candidate_vectors = [self._config_to_vector(cfg) for cfg in candidates]

        # --- Use the 80th percentile of recent y values for y_best
        y_recent = y[-30:] if len(y) >= 30 else y
        y_best_quantile = np.sort(y_recent)[int(0.8 * len(y_recent))]
        y_best_norm = (y_best_quantile - self.y_mean) / self.y_std

        # --- Dynamic xi based on recent variability
        xi = 0.1 + 0.5 * np.std(y_recent)
        print(f"[EI] y_best (raw): {y_best_quantile:.4f}, y_best (norm): {y_best_norm:.4f}, xi: {xi:.4f}")

        # --- Compute Expected Improvement for all candidates
        ei_values = []
        for i, x_vec in enumerate(candidate_vectors):
            mu, sigma = self.gp.predict([x_vec], return_std=True)
            ei = self._expected_improvement(mu[0], sigma[0], y_best_norm, xi=xi)
            ei_values.append(ei)
            if i < 3:
                mu_raw = mu[0] * self.y_std + self.y_mean
                print(f"[{i}] mu={mu[0]:.4f} (norm), mu_raw={mu_raw:.4f}, sigma={sigma[0]:.4f}, EI={ei:.6f}")

        print(f"[EI Stats] Max EI: {np.max(ei_values):.6f}, Mean EI: {np.mean(ei_values):.6f}, Non-zero EI count: {(np.array(ei_values)>1e-6).sum()}")

        # --- Return the candidate with the highest EI
        best_idx = np.argmax(ei_values)
        best_config = candidates[best_idx]
        print(f"[ASK] Selected best config at index {best_idx} with EI: {ei_values[best_idx]:.6f}")

        return best_config, 5

    def tell(self, config: Configuration, result: float, budget: float) -> None:
        """
        Record the result of evaluating a configuration.

        Args:
            config (Configuration): The evaluated configuration.
            result (float): The objective value obtained.
            budget (float): The budget used (ignored in current implementation).
        """
        self.x.append(config)
        self.y.append(result)

        current_best = np.min(self.y) if self.metric == "loss" else np.max(self.y)
        print(f"[TELL] Added config with result: {result:.4f} | Current best ({self.metric}): {current_best:.4f}")
       
        if np.isnan(result) or np.isinf(result):
            print("[Warning] Received invalid result (NaN or Inf). This may break GP model.")


    def _config_to_vector(self, config: dict) -> np.ndarray:
        """
        Convert a configuration dictionary to a normalized numeric vector.

        Args:
            config (dict): A hyperparameter configuration.

        Returns:
            np.ndarray: Normalized vector representation.
        """
        vector = []
        for name in self.hp_names_in_order:
            hp = self.hp_dict[name]

            # Check whether the hyperparameter is active (due to conditional dependencies)
            is_active = True
            if name in self.configspace.get_all_conditional_hyperparameters():
                conditions = self.configspace.get_parent_conditions_of(hp)
                is_active = all(cond.evaluate(config) for cond in conditions)

            if not is_active:
                vector.append(0.0)
                continue

            val = config.get(name, None)

            # Normalize numeric parameters
            if isinstance(hp, (UniformFloatHyperparameter, UniformIntegerHyperparameter)):
                if val is not None:
                    val = float(val) if isinstance(hp, UniformFloatHyperparameter) else int(val)
                    norm_val = (val - hp.lower) / (hp.upper - hp.lower)
                else:
                    norm_val = 0.0
                vector.append(norm_val)

            # Normalize categorical parameters to indices [0,1]
            elif isinstance(hp, CategoricalHyperparameter):
                if isinstance(val, tuple) and len(val) == 1:
                    val = val[0]
                val_str = str(val)
                try:
                    idx = [str(choice) for choice in hp.choices].index(val_str)
                except ValueError:
                    raise ValueError(f"[{name}] Value '{val}' not in choices {hp.choices}")
                norm_val = idx / (len(hp.choices) - 1) if len(hp.choices) > 1 else 0.0
                vector.append(norm_val)

            elif isinstance(hp, Constant):
                vector.append(1.0)

            else:
                raise NotImplementedError(f"Unsupported hyperparameter type: {type(hp)}")

        return np.array(vector)

    def _sample_parameter_random(self, param: Hyperparameter) -> float | int | str:
        """
        Sample a single random value from a hyperparameter.

        Args:
            param (Hyperparameter): A single hyperparameter.

        Returns:
            Value sampled from the parameter.
        """
        rng = np.random.default_rng()
        if isinstance(param, UniformFloatHyperparameter):
            return float(np.exp(rng.uniform(np.log(param.lower), np.log(param.upper)))) if param.log else float(rng.uniform(param.lower, param.upper))
        elif isinstance(param, UniformIntegerHyperparameter):
            return int(np.clip(np.rint(np.exp(rng.uniform(np.log(param.lower), np.log(param.upper)))), param.lower, param.upper)) if param.log else int(rng.integers(param.lower, param.upper + 1))
        elif isinstance(param, CategoricalHyperparameter):
            return str(rng.choice(param.choices))
        elif isinstance(param, Constant):
            return param.value
        else:
            raise NotImplementedError(type(param))

    def _sample_random_config(self) -> dict:
        """
        Sample a valid random configuration from the configspace.

        Returns:
            dict: A sampled hyperparameter configuration.
        """
        config_dict = {}

        # Sample unconditional parameters
        for name in self.configspace.get_all_unconditional_hyperparameters():
            config_dict[name] = self._sample_parameter_random(self.hp_dict[name])

        # Sample conditional parameters if active
        for name in self.configspace.get_all_conditional_hyperparameters():
            hp = self.hp_dict[name]
            conditions = self.configspace.get_parent_conditions_of(hp)
            if all(cond.evaluate(config_dict) for cond in conditions):
                config_dict[name] = self._sample_parameter_random(hp)

        return config_dict
