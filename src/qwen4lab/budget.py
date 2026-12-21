"""GPU-credit budget calculator with price sensitivity (so the plan survives price moves)."""
from __future__ import annotations

# (stage, n_gpus, hours) - planning assumptions from docs/compute_budget.md, to be
# re-calibrated after the Gate-0 smoke test measures real step times.
DEFAULT_PLAN = [
    ("sft_and_grpo_training", 2, 65.0),
    ("inference_and_benchmarks", 1, 35.0),
    ("failed_runs_and_experiments", 2, 10.0),
]


def gpu_hours(plan=DEFAULT_PLAN) -> float:
    return sum(g * h for _, g, h in plan)


def cost(plan, price_per_gpu_hour: float) -> float:
    return gpu_hours(plan) * price_per_gpu_hour


def scenarios(plan=DEFAULT_PLAN, prices=(3.73, 4.46, 5.76), grant: float = 1000.0) -> list[dict]:
    return [{"price": p, "gpu_hours": gpu_hours(plan), "cost": cost(plan, p),
             "headroom": grant - cost(plan, p), "fits_grant": cost(plan, p) <= grant} for p in prices]


def max_gpu_hours(grant: float, price: float) -> float:
    return grant / price


if __name__ == "__main__":
    print(f"planned GPU-hours: {gpu_hours():.0f}")
    for s in scenarios():
        flag = "OK " if s["fits_grant"] else "OVER"
        print(f"  ${s['price']:.2f}/GPU-h -> ${s['cost']:7.2f}  headroom ${s['headroom']:8.2f}  [{flag}]")
