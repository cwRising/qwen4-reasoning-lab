from pathlib import Path

import pytest

from qwen4lab.budget import (
    DEFAULT_PLAN,
    cost,
    gate_hours,
    gpu_hours,
    max_gpu_hours,
    plan_table,
    price_table,
    scenarios,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def test_documented_budget_is_the_computed_one():
    text = (DOCS / "compute_budget.md").read_text()
    assert plan_table() in text and price_table() in text
    assert f"**{gpu_hours():.0f} H200 GPU-hours**" in text


@pytest.mark.parametrize("page", ["README.md", "docs/lium_application.md"])
def test_every_page_asks_for_the_computed_hours(page):
    text, gates = (ROOT / page).read_text(), gate_hours()
    assert sum(gates.values()) == round(gpu_hours())
    assert f"**{gpu_hours():.0f} H200 GPU-hours**" in text or f"**Request: {gpu_hours():.0f} H200 GPU-hours.**" in text
    rows = [line for line in text.splitlines() if line.startswith("|")]
    for stage, key in (("Sampling", "2"), ("GRPO", "3"), ("omparison", "4"), ("Reserve, 25%", "reserve")):
        assert any(stage in row and row.rstrip(" |").endswith(f"| {gates[key]}") for row in rows), (page, stage, gates[key])


def test_hours_count_every_gpu_and_the_reserve():
    plan = [("a", 2, 3.0), ("b", 1, 4.0)]
    assert gpu_hours(plan, reserve=0) == 10.0 and gpu_hours(plan, reserve=0.25) == 12.5
    assert cost(plan, 4.0) == pytest.approx(50.0)


def test_scenarios_flag_a_grant_that_is_too_small():
    low, _, high = scenarios(DEFAULT_PLAN, prices=(3.73, 4.46, 5.76), grant=gpu_hours() * 5)
    assert low["fits_grant"] and not high["fits_grant"] and high["cost"] == pytest.approx(5.76 * gpu_hours())


def test_max_gpu_hours():
    assert max_gpu_hours(1000, 4.0) == 250.0
    assert max_gpu_hours(0, 4.0) == 0.0          # no credit buys no hours


@pytest.mark.parametrize("bad_price", [0, -1.0, float("nan"), float("inf")])
def test_non_positive_or_non_finite_prices_are_rejected(bad_price):
    # A negative price used to yield a negative cost that "fit" any grant,
    # and a zero price crashed max_gpu_hours with ZeroDivisionError.
    with pytest.raises(ValueError, match="price"):
        cost(DEFAULT_PLAN, bad_price)
    with pytest.raises(ValueError, match="price"):
        scenarios(prices=(bad_price,))
    with pytest.raises(ValueError, match="price"):
        max_gpu_hours(1000, bad_price)


@pytest.mark.parametrize("bad_grant", [-100.0, float("nan"), float("inf")])
def test_negative_or_non_finite_grants_are_rejected(bad_grant):
    with pytest.raises(ValueError, match="grant"):
        scenarios(grant=bad_grant)
    with pytest.raises(ValueError, match="grant"):
        max_gpu_hours(bad_grant, 4.0)


@pytest.mark.parametrize("bad", [True, "4.0", None])
def test_bool_and_non_numeric_money_is_rejected(bad):
    # True is an int subclass and used to silently mean $1/GPU-hour.
    with pytest.raises(TypeError):
        cost(DEFAULT_PLAN, bad)
    with pytest.raises(TypeError):
        max_gpu_hours(bad, 4.0)
