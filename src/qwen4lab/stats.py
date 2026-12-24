"""Small-sample statistics used by the evaluation, in plain Python so the publish gate can recompute them anywhere."""
from __future__ import annotations

import math
from typing import Sequence

Z95 = 1.959963984540054


def wilson_interval(successes: float, n: int, z: float = Z95) -> tuple[float, float]:
    """95% interval for a proportion. Unlike the bootstrap or the textbook p +- 1.96 se it stays honest at the edge:
    12 correct out of 12 gives [75.8%, 100%], where resampling twelve successes can only ever return 100%."""
    if n < 1 or not 0 <= successes <= n:
        raise ValueError(f"need 0 <= successes <= n and n >= 1, got {successes!r} of {n!r}")
    p, z2 = successes / n, z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return (0.0 if successes == 0 else max(0.0, centre - half), 1.0 if successes == n else min(1.0, centre + half))


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values: compare each with 0.05 and the chance of ANY false discovery stays below 5%."""
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError(f"p-values must lie in [0, 1], got {list(p_values)!r}")
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def _log_binom_pmf(k: int, n: int, p: float) -> float:
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + (k * math.log(p) if k else 0.0) + ((n - k) * math.log1p(-p) if n - k else 0.0))


def _lower_tail(k: int, m: int, p: float) -> float:
    """P(Bin(m, p) <= k), summed downwards from k with the pmf's recurrence until the terms stop mattering."""
    if k < 0:
        return 0.0
    if k > m * p:  # past the mode the first term can underflow: use the (small) other tail instead
        return 1.0 - _lower_tail(m - k - 1, m, 1 - p)
    term = total = math.exp(_log_binom_pmf(k, m, p))
    for j in range(k, 0, -1):
        term *= j * (1 - p) / ((m - j + 1) * p)
        total += term
        if term < 1e-17 * total:
            break
    return min(1.0, total)


def _critical_values(n: int, flips: float, alpha: float) -> list[tuple[int, float, int]]:
    """(m, P(m problems flip), k): with m flips the two-sided exact test rejects when k or fewer go one way."""
    mean, sd, rows = n * flips, math.sqrt(n * flips * (1 - flips)), []
    for m in range(max(1, int(mean - 6 * sd)), min(n, int(mean + 6 * sd) + 1) + 1):
        k = max(-1, int(m / 2 - math.sqrt(m)))
        while k >= 0 and 2 * _lower_tail(k, m, 0.5) > alpha:
            k -= 1
        while k + 1 <= m // 2 and 2 * _lower_tail(k + 1, m, 0.5) <= alpha:
            k += 1
        if k >= 0:
            rows.append((m, math.exp(_log_binom_pmf(m, n, flips)), k))
    return rows


def _power(critical, flips: float, gain: float) -> float:
    up = min((1 + gain / flips) / 2, 1 - 1e-12)
    return min(1.0, sum(w * (_lower_tail(k, m, up) + _lower_tail(k, m, 1 - up)) for m, w, k in critical))


def mcnemar_power(n: int, flips: float, gain: float, alpha: float = 0.05) -> float:
    """Exact power of the two-sided exact McNemar test for n paired problems.

    flips: share of problems whose verdict differs between the two models; gain: true accuracy difference (tuned - base),
    so a share (flips + gain) / 2 turns right and (flips - gain) / 2 turns wrong."""
    if not 0 < flips < 1 or not 0 <= gain <= flips:
        raise ValueError(f"need 0 < flips < 1 and 0 <= gain <= flips, got {flips!r}, {gain!r}")
    return _power(_critical_values(n, flips, alpha), flips, gain)


def detectable_gain(n: int, flips: float, power: float = 0.8, alpha: float = 0.05) -> float | None:
    """Smallest true gain the exact McNemar test finds with the given power; None if even gain = flips is not enough."""
    if not 0 < flips < 1:
        raise ValueError(f"need 0 < flips < 1, got {flips!r}")
    critical = _critical_values(n, flips, alpha)
    if _power(critical, flips, flips) < power:
        return None
    lo, hi = 0.0, flips
    for _ in range(18):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if _power(critical, flips, mid) >= power else (mid, hi)
    return hi


TEST_SETS = {"GSM8K": 1319, "ARC-Challenge": 1172, "LogiQA": 651, "MATH-500": 500}


def resolution_table(flips=(0.04, 0.08, 0.15, 0.20, 0.30)) -> str:
    """Markdown: smallest gain, in points, found with 80% power, for each test set and for all of them pooled."""
    sizes = {"**All four, pooled**": sum(TEST_SETS.values()), **TEST_SETS}
    rows = ["| Problems whose verdict flips | " + " | ".join(f"{f:.0%}" for f in flips) + " |", "|:--|" + "--:|" * len(flips)]
    for name, n in sizes.items():
        rows.append(f"| {name} ({n:,}) | " + " | ".join(f"{100 * detectable_gain(n, f):.1f}" for f in flips) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    print(resolution_table())
