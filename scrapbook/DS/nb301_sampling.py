scenario = "nb301"
instance = "CIFAR"

bench = BenchmarkSet(scenario, instance)
cs: ConfigurationSpace = bench.get_opt_space(drop_fidelity_params=True)

config_dict = {}
for param_name in cs.get_all_unconditional_hyperparameters():
    param = ConfigurationSpace_get(cs, param_name=param_name)
    config_dict[param_name] = sample_parameter_random(param)
params_to_check = list(config_dict.keys())
while True:
    new_params = []
    for param_name in params_to_check:
        for cond in cs.get_child_conditions_of(param_name):
            if cond.child not in config_dict and cond.evaluate(config_dict):
                new_params.append(cond.child.name)
    if len(new_params) == 0:
        break
    for param_name in new_params:
        param = ConfigurationSpace_get(cs, param_name=param_name)
        config_dict[param_name] = sample = sample_parameter_random(param)
    # This only works in the simplified assumption that we don't need any transitive conditions
    # which is the case for our benchmarks, to deal with transitive relations we can't overwrite
    # but instead have to explicitly check if all children of a node are either sampled or won't
    # be sampled.
    params_to_check = new_params
conf = Configuration(configuration_space=cs, values=config_dict)
print(conf)

cs.get_conditions()
