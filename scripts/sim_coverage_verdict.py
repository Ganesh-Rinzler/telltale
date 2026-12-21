"""Noise in a test-coverage verdict on 100 engines. PROBABILITY CALCULATION, NOT A RESULT.

Usage:
    uv run python scripts/sim_coverage_verdict.py

Print-only and exact (no random numbers, no project data, no model, no file read or written).
The figures support the verdict rule in docs/plans/21-12-2026_plan_coverage-evaluation.md.

With 20 calibration points and rank 19, the true coverage of a valid 90% conformal interval
varies with the calibration draw as Beta(19, 2), if calibration and test points are
exchangeable. Given that coverage p, the number of the 100 test engines covered is
Binomial(100, p), one point per engine. Together: a beta-binomial.
"""

from math import comb, exp, lgamma

N_TEST = 100
A, B = 19, 2  # rank and n_calibration + 1 - rank
BANDS = ((75, 97), (80, 95), (80, 97), (80, 99), (80, 100), (85, 97))


def binomial(k: int, p: float) -> float:
    return comb(N_TEST, k) * p**k * (1 - p) ** (N_TEST - k)


def beta_binomial(k: int) -> float:
    def log_beta(a: float, b: float) -> float:
        return lgamma(a) + lgamma(b) - lgamma(a + b)

    return comb(N_TEST, k) * exp(log_beta(A + k, B + N_TEST - k) - log_beta(A, B))


def main() -> None:
    print("PROBABILITY CALCULATION on assumptions, not a result.\n")
    valid = [beta_binomial(k) for k in range(N_TEST + 1)]
    mean = sum(k * w for k, w in enumerate(valid)) / N_TEST
    sd = sum((k / N_TEST - mean) ** 2 * w for k, w in enumerate(valid)) ** 0.5
    print(f"Valid 90% method, observed test coverage: mean {mean:.3f}, sd {sd:.3f}")
    for low in (75, 80, 85):
        print(f"  P(coverage < {low / 100:.2f}) = {sum(valid[:low]):.3f}")
    for high in (95, 97, 99):
        print(f"  P(coverage > {high / 100:.2f}) = {sum(valid[high + 1 :]):.3f}")

    print("\nP(FAIL) for a valid method, by pass band")
    for low, high in BANDS:
        fail = 1 - sum(valid[low : high + 1])
        print(f"  [{low / 100:.2f}, {high / 100:.2f}]  {fail:.3f}")

    print("\nP(PASS) when the true coverage on test engines is fixed at p")
    header = "  ".join(f"[{lo / 100:.2f},{hi / 100:.2f}]" for lo, hi in BANDS)
    print(f"  {'p':<6}{header}")
    for p in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.97, 0.99):
        row = "  ".join(
            f"{sum(binomial(k, p) for k in range(lo, hi + 1)):>11.3f}" for lo, hi in BANDS
        )
        print(f"  {p:<6.2f}{row}")


if __name__ == "__main__":
    main()
