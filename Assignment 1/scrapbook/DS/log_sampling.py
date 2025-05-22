import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    rng = np.random.default_rng(0)
    range_min = 1.0
    range_max = 1000.0
    num_samples = 10000

    uniform_samples = rng.uniform(range_min, range_max, size=num_samples)
    log_uniform_samples = np.exp(
        rng.uniform(np.log(range_min), np.log(range_max), size=num_samples)
    )

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.hist(uniform_samples, bins=50, density=True)
    plt.title("Uniform Sampling")
    plt.xlabel("Value")
    plt.ylabel("Density")

    plt.subplot(1, 2, 2)
    plt.hist(log_uniform_samples, bins=50, density=True)
    plt.title("Log-Uniform Sampling")
    plt.xlabel("Value")
    plt.ylabel("Density")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
