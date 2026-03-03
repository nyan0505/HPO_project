import math
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from ConfigSpace import ConfigurationSpace, Configuration
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
    Constant,
)
from src.algorithms.common import get_hp_dict, sample_configspace_random
from src.algorithms.hpo_algorithm import HPOAlgorithm

class BayesianOptimisation(HPOAlgorithm):
    def __init__(self, configspace: ConfigurationSpace, fidelity_param: str, metric: str):
        self.configspace = configspace
        self.fidelity_param = fidelity_param
        self.metric = metric

        # --- [수정된 부분] 자원(Fidelity)을 항상 최댓값으로 사용하도록 변경 ---
        self.fidelity_max = float(self.configspace[self.fidelity_param].upper)
        
        if self.fidelity_param == "trainsize":
            self.fidelity_value = 1.0  # 전체 데이터(100%) 사용
        elif self.fidelity_param == "epoch":
            self.fidelity_value = int(self.fidelity_max)  # 최대 epoch까지 끝까지 학습
        else:
            self.fidelity_value = self.configspace[self.fidelity_param].upper

        self.hp_dict = get_hp_dict(configspace)
        self.hp_names_in_order = [hp.name for hp in configspace.get_hyperparameters() if hp.name != fidelity_param]

        self.x = []
        self.y = []

        self.n_init = 5
        self.xi = 0.01
        self.eps = 1e-8
        self.num_candidates = 100
        self.max_evals = 80

        self.seed = 0
        self._rng = None
        self.gp = GaussianProcessRegressor(alpha=1e-6, normalize_y=True)

    def _normal_pdf(self, z: float) -> float:
        return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    def _normal_cdf(self, z: float) -> float:
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    def _expected_improvement(self, mu: float, sigma: float, y_best: float) -> float:
        if sigma < self.eps:
            return 0.0
        improvement = mu - y_best - self.xi
        z = improvement / sigma
        return improvement * self._normal_cdf(z) + sigma * self._normal_pdf(z)

    def ask(self) -> tuple[dict | None, float | None]:
        if len(self.x) >= self.max_evals:
            return None, None

        if len(self.x) < self.n_init:
            config = self._sample_random_config()
            return config, config[self.fidelity_param] / self.fidelity_max

        X = np.array([self._config_to_vector(cfg) for cfg in self.x])
        y = np.array(self.y)

        if X.shape[0] < 2:
            config = self._sample_random_config()
            return config, config[self.fidelity_param] / self.fidelity_max

        self.gp.fit(X, y)
        y_best = float(np.max(y))

        candidates = [self._sample_random_config() for _ in range(self.num_candidates)]
        candidate_vectors = np.array([self._config_to_vector(cfg) for cfg in candidates])
        ei_values = []

        for x_vec in candidate_vectors:
            mu, sigma = self.gp.predict([x_vec], return_std=True)
            ei = self._expected_improvement(mu[0], sigma[0], y_best)
            ei_values.append(ei)

        best_idx = int(np.argmax(ei_values))
        best_config = candidates[best_idx]
        return best_config, best_config[self.fidelity_param] / self.fidelity_max

    def tell(self, config: Configuration, result: float, budget: float) -> None:
        self.x.append(config)
        self.y.append(result)

    def _get_rng(self):
        if self._rng is None:
            self._rng = np.random.default_rng(self.seed)
        return self._rng

    def _config_to_vector(self, config) -> np.ndarray:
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

    def _sample_random_config(self) -> dict:
        config = sample_configspace_random(self.configspace, random_=self._get_rng())
        config[self.fidelity_param] = self.fidelity_value
        return config