from build_configspace import build_lean_configspace
from pymoo_algo import run_multiple_nsga2
from pymoo_algo import run_multiple_spea2
from pymoo_algo import run_multiple_moead
from sms_with_kriging import run_multiple_sms_emoa_with_kriging
from sms_emoa import run_multiple_sms_emoa

import openml

def main():
    print("=== Preparing dataset ===")
    dataset = openml.datasets.get_dataset(1471)
    df, _, _, _ = dataset.get_data()
    target_name = dataset.default_target_attribute
    df = df.sample(frac=0.2, random_state=42)
    cs = build_lean_configspace()
    pop_size = 50
    n_gen = 500

    # # SMS-EMOA
    print("=== Running SMS-EMOA ===")
    sms_result = run_multiple_sms_emoa(df, cs, pop_size, n_gen, target_name, n_runs=5)

    # NSGA-II
    # print("=== Running NSGA-II ===")
    # nsga_result = run_multiple_nsga2(df, cs, pop_size, n_gen, target_name, n_runs=5)

    # SPEA2
    print("=== Running SPEA2 ===")
    spea_result = run_multiple_spea2(df, cs, pop_size, n_gen, target_name, n_runs=2)

    # MOEA/D
    print("=== Running MOEA/D ===")
    moead_result = run_multiple_moead(df, cs, pop_size, n_gen, target_name, n_runs=2)

    # SMS-EMOA with Kriging surrogate model
    print("=== Running SMS-EMOA (Multiple Runs: Kriging Mean) ===")
    run_multiple_sms_emoa_with_kriging(df, cs, pop_size, n_gen, target_name, mode="kriging_mean", n_runs=5)

    print("=== Running SMS-EMOA (Multiple Runs: Kriging Lower Bound) ===")
    run_multiple_sms_emoa_with_kriging(df, cs, pop_size, n_gen, target_name, mode="kriging_lb", n_runs=5)

    # print("=== All runs completed ===")

if __name__ == "__main__":
    main()
