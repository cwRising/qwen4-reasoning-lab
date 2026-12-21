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
