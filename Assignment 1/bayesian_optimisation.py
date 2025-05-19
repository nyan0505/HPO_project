from ConfigSpace import ConfigurationSpace, Configuration
from hpo_algorithm import HPOAlgorithm
from sklearn.gaussian_process import GaussianProcessRegressor
import numpy as np
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

class BayesianOptimisation(HPOAlgorithm):
    #fidelity_param = epoch, trainsize
    #metric = val_acc, acc
    def __init__(self, configspace: ConfigurationSpace, fidelity_param: str, metric: str):
        self.configspace = configspace
        self.fidelity_param = fidelity_param

        self.metric = metric
        self.x = [] #store configuration
        self.y = [] #store metric
        self.gp = GaussianProcessRegressor()
        self.hp_dict = dict(self.configspace)
        self.fidelity_hp = self.hp_dict[self.fidelity_param]
        self.n_init = 5 #init number of sample
    
        
    def ask(self) -> tuple[dict, float]:
        n_random = 3  # exploration 수
        n_top = 2     # exploitation 수
        candidates = []

        # Exploration: random sampling
        for _ in range(n_random):
            config = self._manual_sample_config()
            candidates.append(config)

        # Exploitation: top configs from past
        if len(self.x) >= self.n_init:
            y_array = np.array(self.y)
            top_indices = np.argsort(y_array)[:n_top]  # top-performing configs

            for idx in top_indices:
                base_config_vec = self.x[idx]
                base_config = self._vector_to_config(base_config_vec)
                refined_config = self._local_search(base_config, min(self.y))
                candidates.append(refined_config)

        # Evaluate EI and pick best
        best_config = None
        best_ei = -float("inf")
        y_best = min(self.y) if self.y else float("inf")

        for config in candidates:
            x_vec = self._config_to_vector(config)
            mu, sigma = self.gp.predict([x_vec], return_std=True)

            # Robust scalar extraction
            mu_val = np.asarray(mu).item()
            sigma_val = np.asarray(sigma).item()

            ei = self._expected_improvement(mu_val, sigma_val, y_best)

            if ei > best_ei:
                best_ei = ei
                best_config = config
        if self.fidelity_param == "epoch":
            budget = best_config[self.fidelity_param]/self.fidelity_hp.upper
        else:
            budget = best_config[self.fidelity_param]


      
        return self._strip_inactive_hyperparameters(best_config), budget



    def tell(self, config: Configuration, result: float, budget) -> None:
            x_vec = self._config_to_vector(config)

            self.x.append(x_vec)
            self.y.append(-result) 
            # update GP
            X = np.array(self.x)
            Y = np.array(self.y)
            self.gp.fit(X, Y)

     
    def _manual_sample_config(self) -> dict:
        config = {}

        # Step 1: Sample all unconditional hyperparameters
        for hp in self.configspace.get_hyperparameters():
            name = hp.name
            conditions = self.configspace.get_conditions()
            cond_dict = {cond.child.name: cond for cond in conditions}

            if name not in cond_dict:
                config[name] = self._sample_single_hp(hp)

        # Step 2: Iteratively sample conditional hyperparameters
        max_iterations = 100  # safety limit to prevent infinite loop
        iteration = 0
        changed = True

        while changed and iteration < max_iterations:
            changed = False
            iteration += 1

            for hp in self.configspace.get_hyperparameters():
                name = hp.name
                if name in config:
                    continue

                # Get all conditions where this hyperparameter is a child
                conds = [cond for cond in self.configspace.get_conditions() if cond.child.name == name]

                # If no conditions or condition is satisfied, sample the hyperparameter
                if not conds or conds[0].evaluate(config):
                    config[name] = self._sample_single_hp(hp)
                    changed = True

        # Check if the loop exited due to hitting the iteration limit
        if iteration >= max_iterations:
            raise RuntimeError("Exceeded maximum iterations while resolving conditional hyperparameters. "
                            "Please check for circular or unsatisfiable conditions in the ConfigSpace.")

        return self._strip_inactive_hyperparameters(config)


    def _sample_single_hp(self, hp):
        if isinstance(hp, UniformFloatHyperparameter):
            return float(np.random.uniform(hp.lower, hp.upper))
        elif isinstance(hp, UniformIntegerHyperparameter):
            return int(np.random.randint(hp.lower, hp.upper + 1))
        elif isinstance(hp, CategoricalHyperparameter):
            return np.random.choice(hp.choices)
        else:
            raise ValueError(f"Unsupported hyperparameter type: {type(hp)}")
        
        
    def _config_to_vector(self, config: dict) -> np.ndarray:

        vector = []
        for name, hp in self.hp_dict.items():
            # Normalize float hyperparameters to [0, 1]
            if isinstance(hp, UniformFloatHyperparameter):
                if name in config:
                    val = config[name]
                    norm_val = (val - hp.lower) / (hp.upper - hp.lower)
                    vector.append(norm_val)
                else:
                    vector.append(0.0)  # Default value if not present in config

            # Normalize integer hyperparameters to [0, 1]
            elif isinstance(hp, UniformIntegerHyperparameter):
                if name in config:
                    val = config[name]
                    norm_val = (val - hp.lower) / (hp.upper - hp.lower)
                    vector.append(norm_val)
                else:
                    vector.append(0.0)  # Default value if not present in config

            # Encode categorical hyperparameters as one-hot vectors
            elif isinstance(hp, CategoricalHyperparameter):
                val = config.get(name, None)
                one_hot = []
                for choice in hp.choices:
                    one_hot.append(1.0 if val == choice else 0.0)
                vector.extend(one_hot)

            else:
                # Raise an error for unsupported hyperparameter types
                raise ValueError(f"Unsupported hyperparameter type: {type(hp)}")

        return np.array(vector)



    def _vector_to_config(self, vector: np.ndarray) -> dict:
        config = {}
        idx = 0
        for name, hp in self.hp_dict.items():
            if isinstance(hp, UniformFloatHyperparameter):
                val = vector[idx] * (hp.upper - hp.lower) + hp.lower
                config[name] = float(val)
                idx += 1
            elif isinstance(hp, UniformIntegerHyperparameter):
                val = int(round(vector[idx] * (hp.upper - hp.lower) + hp.lower))
                config[name] = val
                idx += 1
            elif isinstance(hp, CategoricalHyperparameter):
                num_choices = len(hp.choices)
                one_hot = vector[idx:idx + num_choices]
                choice_idx = int(np.argmax(one_hot))
                config[name] = hp.choices[choice_idx]
                idx += num_choices
            else:
                raise ValueError(f"Unsupported hyperparameter type: {type(hp)}")

        return config



    def _local_search(self, config: dict, y_best: float) -> dict:

        improved = True
        current_config = config
        best_config = config

        # Convert the initial configuration to a normalized vector and predict with GP
        x_vec = self._config_to_vector(config)
        mu, sigma = self.gp.predict([x_vec], return_std=True)
        best_ei = self._expected_improvement(mu[0], sigma[0], y_best)

        while improved:
            improved = False

            # Generate neighboring configurations by perturbing current one
            neighbors = self._generate_neighbors(current_config)

            for neighbor in neighbors:
                # Convert neighbor to vector and compute its EI
                x_vec = self._config_to_vector(neighbor)
                mu, sigma = self.gp.predict([x_vec], return_std=True)
                ei = self._expected_improvement(mu[0], sigma[0], y_best)

                # If a neighbor has higher EI, move to it and repeat search
                if ei > best_ei:
                    best_ei = ei
                    best_config = neighbor
                    improved = True
                    break  # Greedy: take the first improving neighbor

            # Update the current configuration to the best one found so far
            current_config = best_config

        return best_config

    def _generate_neighbors(self, config: dict) -> list[dict]:
        neighbors = []
        active_names = self._get_active_hyperparameters(config)

        for name in active_names:
            hp = self.hp_dict[name]
            if name not in config:
                config[name] = self._sample_single_hp(hp)

            val = config[name]
            base_config = config.copy()

            if isinstance(hp, UniformFloatHyperparameter):
                for _ in range(10):  # try up to 10 times to avoid duplicates
                    step = (hp.upper - hp.lower) * 0.1
                    delta = np.random.choice([-step, step])
                    new_val = np.clip(val + delta, hp.lower, hp.upper)
                    if new_val != val:
                        new_config = base_config.copy()
                        new_config[name] = new_val
                        neighbors.append(new_config)
                        break

            elif isinstance(hp, UniformIntegerHyperparameter):
                for _ in range(10):
                    delta = np.random.choice([-1, 1])
                    new_val = int(np.clip(val + delta, hp.lower, hp.upper))
                    if new_val != val:
                        new_config = base_config.copy()
                        new_config[name] = new_val
                        neighbors.append(new_config)
                        break

            elif isinstance(hp, CategoricalHyperparameter):
                choices = [c for c in hp.choices if c != val]
                if choices:
                    new_val = np.random.choice(choices)
                    new_config = base_config.copy()
                    new_config[name] = new_val
                    neighbors.append(new_config)

        return neighbors



    #calculate EI
    def _expected_improvement(self, mu, sigma, best_y):
        epsilon = 1e-8
        #ignore the config with too small sigma for the stable result
        if sigma < epsilon:
            return 0.0
        z = (best_y - mu) / sigma
        phi = (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * z**2)
        Phi = 0.5 * (1 + np.math.erf(z / np.sqrt(2)))
        ei = (best_y - mu) * Phi + sigma * phi
        return ei

    def _get_active_hyperparameters(self, config: dict) -> list[str]:

        active = set()
        conditions = self.configspace.get_conditions()

        # Build a mapping from child hyperparameter name to its condition
        cond_dict = {cond.child.name: cond for cond in conditions}

        changed = True
        iteration = 0
        max_iterations = 100  # Safety limit to prevent infinite loop

        while changed and iteration < max_iterations:
            changed = False
            iteration += 1

            for hp in self.configspace.get_hyperparameters():
                name = hp.name
                if name in active:
                    continue

                if name not in cond_dict:
                    # Unconditional hyperparameters are always active
                    active.add(name)
                    changed = True
                else:
                    # Add hyperparameter if its condition is satisfied under the current config
                    cond = cond_dict[name]
                    if cond.evaluate(config):
                        active.add(name)
                        changed = True

        if iteration >= max_iterations:
            raise RuntimeError("Exceeded maximum iterations in _get_active_hyperparameters. "
                            "This may indicate circular or malformed conditional dependencies.")

        return list(active)

        
    #delete all inactive hyperparameters
    def _strip_inactive_hyperparameters(self, config: dict) -> dict:
        active_names = set(self._get_active_hyperparameters(config))
        return {k: v for k, v in config.items() if k in active_names}

