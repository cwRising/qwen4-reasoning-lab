# Compute budget

Planning numbers for a **$1,000** credit request (Lium bills per second, no minimum; credits expire after 90 days).
These are *estimates*, not measurements; Gate 0 replaces them with measured step times.

## Price sensitivity
Live H200 asks on Lium at the time of writing: **$3.73-$5.76 per GPU-hour** (varies by provider and stock).
Planned usage = 2 GPU x 65 h (SFT+GRPO) + 1 GPU x 35 h (eval/sampling) + 2 GPU x 10 h (reruns) = **185 GPU-hours**.

| $/GPU-h | total | headroom vs $1,000 |
|---|---|---|
| 3.73 | $690 | +$310 |
| 4.46 | $825 | +$175 |
| 5.76 | $1,066 | **-$66 (over)** |

(`python -m qwen4lab.budget` reproduces this table.) At the top of the price range the full plan does not fit,
which is why spending is gated and GRPO is the first thing to shrink.

## Gates and hard caps
| Gate | Cap | Contents |
|---|---|---|
| 0 smoke test | $30 | environment, template, memory fit, 20-step GRPO, throughput calibration |
| 1 baseline | $60 | base model on 4 test sets |
| 2 RFT + SFT | $300 | sampling, 1-3 short SFT runs, val-based checkpoint choice, eval of SFT model |
| 3 GRPO | $350 | one main run + at most one repair run |
| 4 final | $120 | final evals (multiple samples per problem), report |
| reserve | $140 | reruns / preemption |

Rules: set a spend limit before every start; stop pods immediately when idle; save adapters every 25-50 steps to
persistent storage (spot pods can disappear); after Gate 0, re-derive the caps from measured throughput and
publish the corrected table in this file.

## Sampling-cost formula (for re-calibration)
`GPU-hours = (problems x samples x mean_tokens) / (tokens_per_second x 3600)`.
Reference point from the Hugging Face Qwen4 post: ~2,660 output tokens/s sustained at 64 concurrent requests on one
H200 with MTP speculative decoding (BF16 checkpoint). Measure your own at Gate 0.
