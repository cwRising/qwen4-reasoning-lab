import pytest

from qwen4lab.budget import DEFAULT_PLAN, cost, gpu_hours, max_gpu_hours, scenarios


def test_default_plan_matches_documented_numbers():
    assert gpu_hours() == 185.0                       # 2*65 + 1*35 + 2*10
    assert cost(DEFAULT_PLAN, 3.75) == pytest.approx(693.75)
    assert cost(DEFAULT_PLAN, 4.46) == pytest.approx(825.10)


def test_price_sensitivity_flags_overrun_at_high_prices():
    low, mid, high = scenarios(prices=(3.73, 4.46, 5.76))
    assert low["fits_grant"] and mid["fits_grant"]
    assert not high["fits_grant"] and high["cost"] == pytest.approx(1065.6)   # why the plan needs a gate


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
