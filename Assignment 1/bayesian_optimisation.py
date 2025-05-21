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
from scipy.stats import norm

class BayesianOptimisation(HPOAlgorithm):
    def __init__(self, configspace: ConfigurationSpace, fidelity_param: str, metric: str):
        # Store configuration space and the name of the fidelity parameter (e.g., 'epoch')
        self.configspace = configspace
        self.fidelity_param = fidelity_param
        self.metric = metric

        # Create a mapping from hyperparameter name to hyperparameter object
        self.hp_dict = {hp.name: hp for hp in configspace.get_hyperparameters()}

        # Keep a consistent order of hyperparameters (excluding the fidelity parameter)
        self.hp_names_in_order = [hp.name for hp in configspace.get_hyperparameters() if hp.name != fidelity_param]

        # Storage for evaluated configurations and their results
        self.x = []  # List of configuration dictionaries
        self.y = []  # List of corresponding objective values

        # Initialize the Gaussian Process regressor with default settings
        self.gp = GaussianProcessRegressor()

        # Number of random initial configurations to explore before using Bayesian Optimization
        self.n_init = 5  # Helps with initial space coverage and better GP fitting

        # Parameters for acquisition function
        self.xi = 1.0      # Higher value promotes exploration in early stages
        self.eps = 1e-8    # Small value to avoid division by zero
        self.shrink_sigma = 0.8  # Slight shrinkage of predicted std to balance exploration

        # Number of candidate configurations to sample for acquisition maximization
        self.num_candidates = 100

        # Default budget setting for initial evaluations (e.g., warm start)
        self.default_small_budget = 5

    def _expected_improvement(self, mu: float, sigma: float, y_best: float) -> float:
        """
        Compute Expected Improvement based on GP prediction.
        """
        if sigma < self.eps:
            return 0.0

        adjusted_sigma = sigma * self.shrink_sigma
        z = (mu - y_best - self.xi) / adjusted_sigma
        return (mu - y_best - self.xi) * norm.cdf(z) + adjusted_sigma * norm.pdf(z)

    def ask(self) -> tuple[dict, float]:
        """
        Suggest the next configuration and fidelity level to evaluate.
        """
        if len(self.x) < self.n_init:
            # Initial phase: random sampling
            config = self._sample_random_config()
            config[self.fidelity_param] = 3 if self.fidelity_param == "epoch" else 0.3
            return config, self.default_small_budget

        # Fit GP model on observed data
        X = np.array([self._config_to_vector(cfg) for cfg in self.x])
        y = np.array(self.y)
        self.gp = GaussianProcessRegressor(alpha=1e-2, normalize_y=True)
        self.gp.fit(X, y)

        # Normalize targets manually to compute y_best robustly
        y_mean = np.mean(y)
        y_std = np.std(y) if np.std(y) > self.eps else 1.0
        y_normalized = (y - y_mean) / y_std
        y_best = np.mean(y_normalized)

        # Sample candidates and compute EI for each
        candidates = [self._sample_random_config() for _ in range(self.num_candidates)]
        candidate_vectors = np.array([self._config_to_vector(cfg) for cfg in candidates])
        ei_values = []

        for x_vec in candidate_vectors:
            mu, sigma = self.gp.predict([x_vec], return_std=True)
            ei = self._expected_improvement(mu[0], sigma[0], y_best)
            ei_values.append(ei)

        # Choose the best candidate based on EI
        best_idx = np.argmax(ei_values)
        best_config = candidates[best_idx]

        # Determine budget to use for this config
        budget = best_config[self.fidelity_param] / 5 if self.fidelity_param == "epoch" else 10
        return best_config, budget

    def tell(self, config: Configuration, result: float, budget: float) -> None:
        """
        Report the evaluation result of a configuration.
        """
        self.x.append(config)
        self.y.append(result)

    def _config_to_vector(self, config) -> np.ndarray:
        """
        Convert a config dict into a normalized numeric vector (excluding fidelity).
        """
        if isinstance(config, Configuration):
            config = config.get_dictionary()

        vector = []
        for name in self.hp_names_in_order:
            hp = self.hp_dict[name]
            val = config.get(name, None)

            if isinstance(hp, (UniformFloatHyperparameter, UniformIntegerHyperparameter)):
                norm_val = (float(val) - hp.lower) / (hp.upper - hp.lower) if val is not None else 0.0
                vector.append(norm_val)
            elif isinstance(hp, CategoricalHyperparameter):
                choices = [str(choice) for choice in hp.choices]
                idx = choices.index(str(val)) if val is not None else 0
                norm_val = idx / (len(choices) - 1) if len(choices) > 1 else 0.0
                vector.append(norm_val)
            elif isinstance(hp, Constant):
                vector.append(float(hp.value))
            else:
                raise NotImplementedError(f"Unsupported hyperparameter type: {type(hp)}")

        return np.array(vector)

    def _sample_parameter_random(self, param: Hyperparameter) -> float | int | str:
        """
        Randomly sample one hyperparameter value (respects log scale).
        """
        rng = np.random.default_rng()

        if isinstance(param, UniformFloatHyperparameter):
            return float(np.exp(rng.uniform(np.log(param.lower), np.log(param.upper)))) if param.log else float(rng.uniform(param.lower, param.upper))

        elif isinstance(param, UniformIntegerHyperparameter):
            if param.log:
                sampled = int(np.clip(np.rint(np.exp(rng.uniform(np.log(param.lower), np.log(param.upper)))), param.lower, param.upper))
            else:
                sampled = int(rng.integers(param.lower, param.upper + 1))
            return sampled

        elif isinstance(param, CategoricalHyperparameter):
            return str(rng.choice(param.choices))

        elif isinstance(param, Constant):
            return param.value

        else:
            raise NotImplementedError(type(param))

    def _sample_random_config(self) -> dict:
        """
        Randomly sample a valid configuration from the config space.
        """
        config_dict = {}

        # Sample unconditional hyperparameters
        for name in self.configspace.get_all_unconditional_hyperparameters():
            config_dict[name] = self._sample_parameter_random(self.hp_dict[name])

        # Conditionally sample other hyperparameters
        for name in self.configspace.get_all_conditional_hyperparameters():
            hp = self.hp_dict[name]
            conditions = self.configspace.get_parent_conditions_of(hp)
            if all(cond.evaluate(config_dict) for cond in conditions):
                config_dict[name] = self._sample_parameter_random(hp)

        return config_dict
