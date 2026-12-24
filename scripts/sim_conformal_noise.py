"""Sampling noise of conformal coverage with 20 calibration points. SIMULATION, NOT A RESULT.

Usage:
    uv run python scripts/sim_conformal_noise.py

Print-only. Uses random numbers only: no project data, no model, no file read or written. The
figures support the coverage threshold in docs/plans/21-12-2026_plan_conformal-intervals.md.

Assumes calibration and validation errors are exchangeable and normal on a latent scale. rho is
the correlation between errors of the same validation engine (20 engines x 5 points), which is
not known for the real data.
"""

from statistics import NormalDist

import numpy as np

SEED = 2026
TRIALS = 200_000
N_CALIBRATION = 20
RANK = 19  # ceil((20 + 1) * 0.9)
ENGINES, CUTS = 20, 5
THRESHOLDS = (0.75, 0.80, 0.85, 0.88)
EPS = 1e-9  # a coverage equal to a threshold passes it


def errors(rng: np.random.Generator, rho: float) -> np.ndarray:
    """Standard normal errors, TRIALS x engines x cuts, correlated rho within an engine."""
    shared = rng.standard_normal((TRIALS, ENGINES, 1))
    own = rng.standard_normal((TRIALS, ENGINES, CUTS))
    return np.sqrt(rho) * shared + np.sqrt(1 - rho) * own


def coverage(rng: np.random.Generator, bound: np.ndarray, rho: float) -> np.ndarray:
    """Observed validation coverage of each trial: the share of errors up to its bound."""
    return (errors(rng, rho) <= bound[:, None, None]).mean(axis=(1, 2))


def main() -> None:
    rng = np.random.default_rng(SEED)
    normal = NormalDist()
    print(f"SIMULATION on random numbers, not a result. seed {SEED}, {TRIALS:,} trials.\n")

    scores = np.sort(rng.standard_normal((TRIALS, N_CALIBRATION)), axis=1)[:, RANK - 1]
    true_coverage = np.vectorize(normal.cdf)(scores)
    print(f"true coverage: mean {true_coverage.mean():.3f}, sd {true_coverage.std():.3f}")
    for t in THRESHOLDS:
        print(f"  P(true coverage < {t:.2f}) = {(true_coverage < t).mean():.3f}")

    print("\nvalid method: observed validation coverage, P(fail) by threshold")
    for rho in (0.0, 0.25, 0.5, 1.0):
        c = coverage(rng, scores, rho)
        fails = "  ".join(f"{t:.2f}:{(c < t - EPS).mean():.3f}" for t in THRESHOLDS)
        print(f"  rho {rho:.2f} mean {c.mean():.3f} sd {c.std():.3f} | {fails}")

    print("\nunder-covering method, P(pass) by threshold")
    for p in (0.60, 0.70, 0.75, 0.80):
        bound = np.full(TRIALS, normal.inv_cdf(p))
        for rho in (0.25, 0.5):
            c = coverage(rng, bound, rho)
            passes = "  ".join(f"{t:.2f}:{(c >= t - EPS).mean():.3f}" for t in THRESHOLDS)
            print(f"  true {p:.2f} rho {rho:.2f} | {passes}")

    # Late misses: symmetric half-width from 20 absolute errors; bias shifts predictions late.
    half = np.sort(np.abs(rng.standard_normal((TRIALS, N_CALIBRATION))), axis=1)[:, RANK - 1]
    print("\nlate-miss share (truth below the lower bound)")
    for rho in (0.25, 0.5):
        for bias in (0.0, 0.5):
            share = (errors(rng, rho) + bias > half[:, None, None]).mean(axis=(1, 2))
            print(
                f"  rho {rho:.2f} bias {bias:.1f} sd: mean {share.mean():.3f}, "
                f"P(share > 0.10) {(share > 0.10 + EPS).mean():.3f}"
            )


if __name__ == "__main__":
    main()
