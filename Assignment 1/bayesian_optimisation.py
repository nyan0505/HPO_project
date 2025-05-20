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
        # Initialize configuration space and store fidelity parameter (e.g., 'epoch')
        self.configspace = configspace
        self.fidelity_param = fidelity_param
        self.metric = metric

        # Create a dictionary to easily access hyperparameters by name
        self.hp_dict = {hp.name: hp for hp in configspace.get_hyperparameters()}

        # Maintain the consistent order of hyperparameter names (excluding fidelity param)
        self.hp_names_in_order = [hp.name for hp in configspace.get_hyperparameters() if hp.name != fidelity_param]

        # Stores configurations and results from previous evaluations
        self.x = []
        self.y = []

        # Initialize the Gaussian Process regressor
        self.gp = GaussianProcessRegressor()

        # Number of initial random configurations to evaluate before using BO
        self.n_init = 5

    def _expected_improvement(self, mu: float, sigma: float, y_best: float, xi: float = 0.001, eps: float = 1e-8) -> float:
        """
        Compute the Expected Improvement acquisition value.
        mu: predicted mean from the GP
        sigma: predicted standard deviation
        y_best: best observed value so far (in normalized scale)
        xi: exploration-exploitation trade-off parameter (smaller favors exploitation)
        """
        if sigma < eps:
            return 0.0  # Avoid division by zero or numerical instability

        # Slightly shrink sigma to promote exploration without becoming too aggressive
        adjusted_sigma = sigma * 0.8
        z = (mu - y_best - xi) / adjusted_sigma
        return (mu - y_best - xi) * norm.cdf(z) + adjusted_sigma * norm.pdf(z)

    def ask(self) -> tuple[dict, float]:
        """
        Suggest the next configuration and fidelity (budget) level to evaluate.
        Returns a tuple (config_dict, budget).
        """
        # Use random sampling in the initial phase for better coverage of the search space
        if len(self.x) < self.n_init:
            config = self._sample_random_config()

            # Set initial budget (hardcoded to 3 or 0.3 depending on fidelity param scale)
            config[self.fidelity_param] = 3 if self.fidelity_param == "epoch" else 0.3
            return config, 5  # Return a small budget to allow cheap early exploration

        # Prepare training data for GP: inputs X and targets y
        X = np.array([self._config_to_vector(cfg) for cfg in self.x])
        y = np.array(self.y)

        # Refit GP using normalized targets to improve numerical stability and learning
        self.gp = GaussianProcessRegressor(alpha=1e-2, normalize_y=True)
        self.gp.fit(X, y)

        # Manually normalize targets to ensure consistent scaling in EI computation
        y_mean = np.mean(y)
        y_std = np.std(y) if np.std(y) > 1e-8 else 1.0
        y_normalized = (y - y_mean) / y_std
        y_best = np.mean(y_normalized)  # Use mean of normalized y as current "best"

        # Sample multiple random configurations as candidates for evaluation
        candidates = [self._sample_random_config() for _ in range(100)]
        candidate_vectors = np.array([self._config_to_vector(cfg) for cfg in candidates])

        # Compute Expected Improvement for each candidate
        xi = 1  # Use a large xi initially to encourage exploration
        ei_values = []
        for x_vec in candidate_vectors:
            mu, sigma = self.gp.predict([x_vec], return_std=True)
            ei = self._expected_improvement(mu[0], sigma[0], y_best, xi=xi)
            ei_values.append(ei)

        # Select candidate with the highest EI
        best_idx = np.argmax(ei_values)
        best_config = candidates[best_idx]

        # Estimate budget based on fidelity parameter
        budget = best_config[self.fidelity_param] / 5 if self.fidelity_param == "epoch" else 10
        return best_config, budget

    def tell(self, config: Configuration, result: float, budget: float) -> None:
        """
        Report the result of evaluating a configuration.
        Stores the configuration and observed result.
        """
        self.x.append(config)
        self.y.append(result)
        # (Optional) Could track best-so-far value here, depending on the use case

    def _config_to_vector(self, config) -> np.ndarray:
        """
        Convert a configuration dictionary to a normalized numeric vector for the GP.
        Fidelity parameter is excluded from the vector.
        """
        if isinstance(config, Configuration):
            config = config.get_dictionary()

        vector = []
        for name in self.hp_names_in_order:
            hp = self.hp_dict[name]
            val = config.get(name, None)

            # Normalize float/integer hyperparameters to [0, 1]
            if isinstance(hp, (UniformFloatHyperparameter, UniformIntegerHyperparameter)):
                norm_val = (float(val) - hp.lower) / (hp.upper - hp.lower) if val is not None else 0.0
                vector.append(norm_val)

            # Encode categorical variables as normalized indices
            elif isinstance(hp, CategoricalHyperparameter):
                choices = [str(choice) for choice in hp.choices]
                idx = choices.index(str(val)) if val is not None else 0
                norm_val = idx / (len(choices) - 1) if len(choices) > 1 else 0.0
                vector.append(norm_val)

            # Constant hyperparameters are inserted as-is
            elif isinstance(hp, Constant):
                vector.append(float(hp.value))

            else:
                raise NotImplementedError(f"Unsupported hyperparameter type: {type(hp)}")

        return np.array(vector)

    def _sample_parameter_random(self, param: Hyperparameter) -> float | int | str:
        """
        Randomly sample a single hyperparameter value.
        Respects log scale where applicable.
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
        Randomly sample a full configuration, satisfying all conditions in the config space.
        """
        config_dict = {}

        # Sample all unconditional hyperparameters
        for name in self.configspace.get_all_unconditional_hyperparameters():
            config_dict[name] = self._sample_parameter_random(self.hp_dict[name])

        # Sample conditional hyperparameters only if their conditions are satisfied
        for name in self.configspace.get_all_conditional_hyperparameters():
            hp = self.hp_dict[name]
            conditions = self.configspace.get_parent_conditions_of(hp)
            if all(cond.evaluate(config_dict) for cond in conditions):
                config_dict[name] = self._sample_parameter_random(hp)

        return config_dict
