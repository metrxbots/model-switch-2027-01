"""Paired statistics for the preregistered comparisons. Standard library only."""

import math
from statistics import NormalDist

COMPARISONS = 6
Z = NormalDist().inv_cdf(1 - 0.05 / COMPARISONS / 2)  # 99.17% two-sided
MARGIN = 0.03


def _score(b, c, n, delta):
    """Tango's score statistic for: true difference (new minus old) equals delta.

    b = items only the new model passed, c = items only the old model passed.
    """
    linear = -b - c + (2 * n - b + c) * delta
    constant = -c * delta * (1 - delta)
    root = math.sqrt(max(linear * linear - 8 * n * constant, 0.0))
    q = (root - linear) / (4 * n)
    variance = n * (2 * q + delta * (1 - delta))
    gap = b - c - n * delta
    if variance <= 1e-12:
        return 0.0 if abs(gap) < 1e-9 else math.copysign(math.inf, gap)
    return gap / math.sqrt(variance)


def tango_interval(b, c, n, z=Z):
    """Two-sided interval for the paired difference in pass rate, as fractions."""
    if n <= 0 or b < 0 or c < 0 or b + c > n:
        raise ValueError(f"impossible counts b={b} c={c} n={n}")
    estimate = (b - c) / n

    def edge(outside, inside, target):
        for _ in range(100):
            middle = (outside + inside) / 2
            if abs(_score(b, c, n, middle)) > target:
                outside = middle
            else:
                inside = middle
        return (outside + inside) / 2

    return edge(-1.0, estimate, z), edge(1.0, estimate, z)


def verdict(low, high, margin=MARGIN):
    """The preregistered label, most specific first."""
    if low > 0:
        return "better"
    if high < -margin:
        return "worse by more than 3"
    if high < 0:
        return "worse, but by less than 3" if low > -margin else "worse"
    return "holds" if low > -margin else "not decided"


def compare(old_pass, new_pass):
    """old_pass and new_pass map item id to True/False over the same items."""
    if old_pass.keys() != new_pass.keys():
        raise ValueError("the two arms do not cover the same items")
    n = len(old_pass)
    b = sum(new_pass[i] and not old_pass[i] for i in old_pass)
    c = sum(old_pass[i] and not new_pass[i] for i in old_pass)
    low, high = tango_interval(b, c, n)
    return {
        "n": n,
        "old_rate": sum(old_pass.values()) / n,
        "new_rate": sum(new_pass.values()) / n,
        "new_only": b,
        "old_only": c,
        "difference": (b - c) / n,
        "low": low,
        "high": high,
        "verdict": verdict(low, high),
    }


def heterogeneity(results):
    """Does the difference depend on the task? Chi-square, tasks minus one degrees of freedom."""
    if len(results) != 3:
        raise ValueError("the preregistered test is over three tasks")
    differences, weights = [], []
    for r in results:
        b, c, n = r["new_only"], r["old_only"], r["n"]
        variance = (b + c - (b - c) ** 2 / n) / n**2
        if variance <= 0:
            return {"q": None, "p": None, "depends_on_task": False, "note": "a task had no disagreement"}
        differences.append((b - c) / n)
        weights.append(1 / variance)
    mean = sum(d * w for d, w in zip(differences, weights)) / sum(weights)
    q = sum(w * (d - mean) ** 2 for d, w in zip(differences, weights))
    p = math.exp(-q / 2)  # exact upper tail for 2 degrees of freedom
    return {"q": q, "p": p, "depends_on_task": p < 0.025}


def planning_row(n, disagreement, z=Z, margin=MARGIN):
    """Expected half-width, and the chance the lower end clears the margin."""
    error = math.sqrt(disagreement / n)

    def chance(true_difference):
        return NormalDist().cdf((margin + true_difference) / error - z) if error else 1.0

    return {"half_width": z * error, "chance_at_0": chance(0.0), "chance_at_minus_1": chance(-0.01)}
