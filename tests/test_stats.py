import math
import random
from pathlib import Path

import pytest

from qwen4lab.evaluation import accuracy_ci, mcnemar_exact, paired_compare, sign_flip_p
from qwen4lab.stats import detectable_gain, holm, mcnemar_power, resolution_table, wilson_interval


def test_wilson_interval_known_values_and_edges():
    assert wilson_interval(12, 12) == (pytest.approx(0.7575, abs=1e-4), 1.0)      # the bootstrap says [1, 1]
    assert wilson_interval(0, 12)[0] == 0.0 and wilson_interval(0, 12)[1] == pytest.approx(0.2425, abs=1e-4)
    assert wilson_interval(81, 263) == (pytest.approx(0.2553, abs=1e-4), pytest.approx(0.3662, abs=1e-4))   # Newcombe 1998
    for bad in ((-1, 5), (6, 5), (0, 0)):
        with pytest.raises(ValueError):
            wilson_interval(*bad)


def test_accuracy_ci_uses_wilson_only_for_right_or_wrong_problems():
    assert accuracy_ci([1.0] * 12) == wilson_interval(12, 12)
    lo, hi = accuracy_ci([0.5, 1.0, 0.75, 1.0] * 10)                                # several samples per problem
    assert 0.7 < lo < 0.8125 < hi < 0.9


def test_holm_matches_the_textbook_example_and_controls_false_discoveries():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([]) == [] and holm([0.9, 0.9]) == [1.0, 1.0]
    rng = random.Random(1)
    hits = [0, 0]
    for _ in range(4000):
        ps = [rng.random() for _ in range(4)]                                       # four benchmarks, no real effect
        hits[0] += min(ps) < 0.05
        hits[1] += min(holm(ps)) < 0.05
    assert hits[0] / 4000 > 0.15 and hits[1] / 4000 < 0.065


def test_power_agrees_with_simulation_of_the_real_test():
    n, flips, gain, rng = 300, 0.15, 0.06, random.Random(2)
    up = (flips + gain) / 2
    wins = 0
    for _ in range(1500):
        c = b = 0
        for _ in range(n):
            u = rng.random()
            c += u < up
            b += up <= u < flips
        wins += mcnemar_exact(b, c) < 0.05
    assert mcnemar_power(n, flips, gain) == pytest.approx(wins / 1500, abs=0.035)
    assert mcnemar_power(n, flips, 0.0) <= 0.05                                     # an exact test never exceeds alpha


def test_detectable_gain_shrinks_with_n():
    gains = [detectable_gain(n, 0.10) for n in (500, 1319, 3642)]
    assert gains == sorted(gains, reverse=True)
    assert gains[2] == pytest.approx(2.8 * math.sqrt(0.10 / 3642), rel=0.08)        # close to the usual approximation
    assert detectable_gain(20, 0.10) is None                                        # two flips can never be significant


def rec(pid, *correct):
    return [{"id": pid, "correct": c} for c in correct]


def test_paired_compare_picks_the_test_that_fits_the_samples():
    base = [r for i in range(40) for r in rec(f"p{i}", i % 4 != 0)]
    tuned = [r for i in range(40) for r in rec(f"p{i}", i % 8 != 0)]
    one = paired_compare(base, tuned)
    assert one["test"] == "exact McNemar" and one["p"] == one["mcnemar_p"] == mcnemar_exact(0, 5)
    base = [r for i in range(30) for r in rec(f"p{i}", True, True, False, False)]
    tuned = [r for i in range(30) for r in rec(f"p{i}", True, True, True, i % 3 == 0)]
    many = paired_compare(base, tuned)
    assert many["test"] == "sign-flip permutation" and many["p"] < 0.001


def test_sign_flip_equals_mcnemar_for_single_samples():
    diffs = [1.0] * 14 + [-1.0] * 4 + [0.0] * 50
    assert sign_flip_p(diffs) == pytest.approx(mcnemar_exact(4, 14), abs=0.01)
    assert sign_flip_p([0.0, 0.0]) == 1.0


def test_the_documented_resolution_table_is_the_computed_one():
    assert resolution_table() in (Path(__file__).resolve().parents[1] / "docs" / "statistics.md").read_text()
