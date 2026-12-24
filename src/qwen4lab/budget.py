"""GPU-hours for Gates 2-4, derived from stated inputs so that a measurement can replace any of them.

    python -m qwen4lab.budget          # prints the tables of docs/compute_budget.md
"""
from __future__ import annotations

import math
from numbers import Real

# --- inputs ----------------------------------------------------------------------------------------------------------
# Mean tokens per answer in the first real run (results/cpu-smoke and -nothink: 12 problems per benchmark, 2-bit build).
# Twelve answers give a rough mean: MATH-500's thinking mean is 1,340 with, and 710 without, one thought that hit the limit.
# LogiQA was not finished there: its first answers ran to about 2,000 tokens, so 2,500 is assumed.
MEASURED_TOKENS = {"thinking": {"gsm8k": 240, "math500": 1340, "arc_challenge": 140, "logiqa": 2500},
                   "off": {"gsm8k": 250, "math500": 790, "arc_challenge": 190, "logiqa": 2500}}
SAFETY = 2.0                   # harder problems, and the full-precision model, may write more
TEST = {"gsm8k": 1319, "math500": 500, "arc_challenge": 1172, "logiqa": 651}
TRAIN = {"gsm8k": 3000, "math500": 4500, "arc_challenge": 1100, "logiqa": 1400}   # configs/data.yaml, validation included
TOKENS_PER_SECOND = 2660       # one H200, BF16, 64 requests at once: Hugging Face's Qwen4 post
LORA_SLOWDOWN = 1.39           # serving an adapter: TRL's documentation
SECONDS_PER_UPDATE = 108       # at most: Hugging Face's two-H200 Qwen4 job saved update 100 within its 3-hour limit
TOKENS_PER_UPDATE = 6 * 8192   # configs/grpo.yaml: gradient accumulation x token budget
SETUP_HOURS = 2 / 3            # per pod: 114 GB of weights at 500 Mbit/s, then loading
RESERVE = 0.25                 # reruns and stopped spot pods


def tokens(problems: dict[str, int], mode: str, samples: int = 1) -> float:
    return SAFETY * samples * sum(n * MEASURED_TOKENS[mode][name] for name, n in problems.items())


def _plan() -> list[tuple[str, int, float, str]]:
    """(stage, GPUs, hours, basis), assuming the costlier outcome of Gate 1: the thinking mode is trained."""
    adapter_speed = 3600 * TOKENS_PER_SECOND / LORA_SLOWDOWN
    val = {name: n / 10 for name, n in TRAIN.items()}
    return [
        ("Sampling for SFT and GRPO", 1, (tokens(TRAIN, "thinking", 4) + tokens(TRAIN, "off", 4)) / (3600 * TOKENS_PER_SECOND),
         "10,000 problems, 4 answers each, both modes"),
        ("SFT", 1, 3 * 3000 * tokens(TRAIN, "thinking") / sum(TRAIN.values()) / TOKENS_PER_UPDATE * SECONDS_PER_UPDATE / 3600,
         "3 runs of up to 3,000 rows, at GRPO's rate of trained tokens"),
        ("GRPO", 2, (20 + 300 + 300) * SECONDS_PER_UPDATE / 3600,
         "20 trial updates, the main run of 300, one repeat"),
        ("Checkpoint choice", 1, 20 * tokens(val, "thinking") / adapter_speed,
         "20 checkpoints on 1,000 validation problems"),
        ("Final comparison", 1, 3 * (tokens(TEST, "thinking", 8) + tokens(TEST, "off")) / adapter_speed,
         "3 models, 3,642 problems, 8 answers in the trained mode, 1 in the other"),
        ("Starting pods", 1, 7 * SETUP_HOURS, "3 single-GPU and 2 two-GPU pods"),
    ]


DEFAULT_PLAN = [(stage, gpus, hours) for stage, gpus, hours, _ in _plan()]


# --- arithmetic ------------------------------------------------------------------------------------------------------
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


def gpu_hours(plan=DEFAULT_PLAN, reserve: float = RESERVE) -> float:
    return (1 + reserve) * sum(gpus * hours for _, gpus, hours in plan)


def cost(plan, price_per_gpu_hour: float) -> float:
    return gpu_hours(plan) * _validate_price(price_per_gpu_hour)


def scenarios(plan=DEFAULT_PLAN, prices=(3.73, 4.46, 5.76), grant: float = 500.0) -> list[dict]:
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


def gate_hours() -> dict[str, int]:
    """Whole GPU-hours per gate, as the README and the grant request show them; they add up to the rounded total.

    Pods and checkpoint choices count for the gate that needs them (8 of 20 checkpoints are SFT's)."""
    h = {stage: gpus * hours for stage, gpus, hours, _ in _plan()}
    exact = {"2": h["Sampling for SFT and GRPO"] + h["SFT"] + 0.4 * h["Checkpoint choice"] + 2 * SETUP_HOURS,
             "3": h["GRPO"] + 0.6 * h["Checkpoint choice"] + 4 * SETUP_HOURS,
             "4": h["Final comparison"] + SETUP_HOURS,
             "reserve": gpu_hours() - gpu_hours(reserve=0)}
    whole = {k: math.floor(v) for k, v in exact.items()}
    missing = round(gpu_hours()) - sum(whole.values())
    for k in sorted(exact, key=lambda k: whole[k] - exact[k])[:missing]:
        whole[k] += 1
    return whole


def plan_table() -> str:
    lines = ["| Stage | GPUs | Hours | GPU-hours | Basis |", "|:--|--:|--:|--:|:--|"]
    for stage, gpus, hours, basis in _plan():
        lines.append(f"| {stage} | {gpus} | {hours:.1f} | {gpus * hours:.1f} | {basis} |")
    base = gpu_hours(reserve=0)
    lines += [f"| Reserve, {RESERVE:.0%} | | | {gpu_hours() - base:.1f} | reruns and stopped spot pods |",
              f"| **Total** | | | **{gpu_hours():.0f}** | |"]
    return "\n".join(lines)


def price_table() -> str:
    lines = ["| H200 price per GPU-hour | Total |", "|--:|--:|"]
    return "\n".join(lines + [f"| ${s['price']:.2f} | ${s['cost']:,.0f} |" for s in scenarios()])


if __name__ == "__main__":
    print(plan_table(), price_table(), f"Per gate: {gate_hours()}", sep="\n\n")
