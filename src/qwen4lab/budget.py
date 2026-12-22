"""GPU-credit budget calculator with price sensitivity (so the plan survives price moves)."""
from __future__ import annotations

import math
from numbers import Real

# (stage, n_gpus, hours) - planning assumptions from docs/compute_budget.md, to be
# re-calibrated after the Gate-0 smoke test measures real step times.
DEFAULT_PLAN = [
    ("sft_and_grpo_training", 2, 65.0),
    ("inference_and_benchmarks", 1, 35.0),
    ("failed_runs_and_experiments", 2, 10.0),
]


def _validate_price(price: float) -> float:
    # bool is an int subclass: True would silently mean $1/GPU-hour.
    if isinstance(price, bool) or not isinstance(price, Real):
        raise TypeError(f"price must be a real number, got {price!r}")
    price = float(price)
    if not math.isfinite(price) or price <= 0:
        raise ValueError(f"price must be positive and finite, got {price!r}")
    return price


def _validate_grant(grant: float) -> float:
    if isinstance(grant, bool) or not isinstance(grant, Real):
        raise TypeError(f"grant must be a real number, got {grant!r}")
    grant = float(grant)
    # A zero grant is a legitimate "no credit" scenario; a negative one is not.
    if not math.isfinite(grant) or grant < 0:
        raise ValueError(f"grant must be non-negative and finite, got {grant!r}")
    return grant


def gpu_hours(plan=DEFAULT_PLAN) -> float:
    return sum(g * h for _, g, h in plan)


def cost(plan, price_per_gpu_hour: float) -> float:
    return gpu_hours(plan) * _validate_price(price_per_gpu_hour)


def scenarios(plan=DEFAULT_PLAN, prices=(3.73, 4.46, 5.76), grant: float = 1000.0) -> list[dict]:
    grant = _validate_grant(grant)
    hours = gpu_hours(plan)
    rows = []
    for p in prices:
        price = _validate_price(p)
        total = hours * price
        rows.append({"price": price, "gpu_hours": hours, "cost": total,
                     "headroom": grant - total, "fits_grant": total <= grant})
    return rows


def max_gpu_hours(grant: float, price: float) -> float:
    return _validate_grant(grant) / _validate_price(price)


if __name__ == "__main__":
    print(f"planned GPU-hours: {gpu_hours():.0f}")
    for s in scenarios():
        flag = "OK " if s["fits_grant"] else "OVER"
        print(f"  ${s['price']:.2f}/GPU-h -> ${s['cost']:7.2f}  headroom ${s['headroom']:8.2f}  [{flag}]")
