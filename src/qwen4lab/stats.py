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


def mcnemar_power(n: int, flips: float, gain: float, alpha: float = 0.05) -> float:
    """Exact power of the two-sided exact McNemar test for n paired problems.

    flips: share of problems whose verdict differs between the two models; gain: true accuracy difference (tuned - base),
    so a share (flips + gain) / 2 turns right and (flips - gain) / 2 turns wrong."""
    if not 0 < flips < 1 or not 0 <= gain <= flips:
        raise ValueError(f"need 0 < flips < 1 and 0 <= gain <= flips, got {flips!r}, {gain!r}")
    up = min((1 + gain / flips) / 2, 1 - 1e-12)
    mean, sd = n * flips, math.sqrt(n * flips * (1 - flips))
    power = 0.0
    for m in range(max(1, int(mean - 6 * sd)), min(n, int(mean + 6 * sd) + 1) + 1):
        # largest k with 2 * P(Bin(m, 1/2) <= k) <= alpha: the test rejects at <= k or >= m - k
        tail, k = 0.0, -1
        while k + 1 <= m // 2:
            tail += math.exp(_log_binom_pmf(k + 1, m, 0.5))
            if 2 * tail > alpha:
                break
            k += 1
        if k >= 0:
            reject = sum(math.exp(_log_binom_pmf(j, m, up)) + math.exp(_log_binom_pmf(m - j, m, up)) for j in range(k + 1))
            power += math.exp(_log_binom_pmf(m, n, flips)) * reject
    return min(1.0, power)


def detectable_gain(n: int, flips: float, power: float = 0.8, alpha: float = 0.05) -> float | None:
    """Smallest true gain the exact McNemar test finds with the given power; None if even gain = flips is not enough."""
    if mcnemar_power(n, flips, flips, alpha) < power:
        return None
    lo, hi = 0.0, flips
    for _ in range(18):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if mcnemar_power(n, flips, mid, alpha) >= power else (mid, hi)
    return hi
