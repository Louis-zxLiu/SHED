"""Run the complete scoring and selection stage with synthetic, non-sensitive inputs."""

import numpy as np

from shed import Statistics, score, select


def main():
    rng = np.random.default_rng(42)
    # Synthetic per-segment displacement for two layers and eight experts.
    d = rng.uniform(0.1, 1.0, size=(12, 2, 8))
    mass = np.array([20, 4, 16, 8, 30, 10, 40, 5, 25, 3, 25, 5], dtype=float)
    stats = Statistics(d * mass[:, None, None], d**2 * mass[:, None, None], mass)
    scores, scales = score(stats)
    print("Grounding scale", scales["lambda_g"])
    print("Retained experts", select(scores, keep=4, top_k=2))


if __name__ == "__main__":
    main()
