# Compute budget

About **97 H200 GPU-hours** for Gates 2 to 4, or $362 to $559 at Lium's prices. Gates 0 and 1
(the baseline, at most $10 on one H100) come first and are not part of the request.

`python -m qwen4lab.budget` computes both tables from the inputs listed below, and a test keeps this page equal to its output.

| Stage | GPUs | Hours | GPU-hours | Basis |
|:--|--:|--:|--:|:--|
| Sampling for SFT and GRPO | 1 | 9.9 | 9.9 | 10,000 problems, 4 answers each, both modes |
| SFT | 1 | 7.7 | 7.7 | 3 runs of up to 3,000 rows, at GRPO's rate of trained tokens |
| GRPO | 2 | 18.6 | 37.2 | 20 trial updates, the main run of 300, one repeat |
| Checkpoint choice | 1 | 4.0 | 4.0 | 20 checkpoints on 1,000 validation problems |
| Final comparison | 1 | 14.2 | 14.2 | 3 models, 3,642 problems, 8 answers in the trained mode, 1 in the other |
| Starting pods | 1 | 4.7 | 4.7 | 3 single-GPU and 2 two-GPU pods |
| Reserve, 25% | | | 19.4 | reruns and stopped spot pods |
| **Total** | | | **97** | |

| H200 price per GPU-hour | Total |
|--:|--:|
| $3.73 | $362 |
| $4.46 | $433 |
| $5.76 | $559 |

Lium listed H200s at $3.73 to $5.76 per GPU-hour on 2026-12-24 ([lium.io/gpu/h200](https://lium.io/gpu/h200)); it bills by the
second, and granted credit expires after 90 days.

## Where the inputs come from

| Input | Value | Source |
|:--|:--|:--|
| Tokens per answer | 2x the measured means | [first GPU run](../results/gpu-a100-limit50/RESULTS.md): 50 problems per benchmark, FP8 checkpoint on one A100 |
| Generation speed | 2,660 tokens/s | one H200, BF16, 64 requests at once ([Hugging Face](https://huggingface.co/blog/qwen4)) |
| Speed while serving an adapter | 1.39x slower | [TRL documentation](https://huggingface.co/docs/trl/en/async_grpo_trainer) |
| Time per GRPO update | at most 108 s | Hugging Face's Qwen4 job on two H200s saved its adapter at update 100 within a 3-hour limit ([post](https://huggingface.co/blog/qwen4)) |
| Trained tokens per update | up to 49,152 | `configs/grpo.yaml`: 6 passes of 8,192 tokens |
| Starting a pod | 40 minutes | 114 GB of weights at 500 Mbit/s, then loading |

Tokens per answer come from 200 problems; the full baseline measures them, and the speed, on all 3,642. Gate 0 measures the
time per update. This page is recomputed after each of them, before more is spent.

## Rules

* Every pod gets a spend limit before it starts, and is removed when its job ends, whether or not it succeeded.
* Answers and adapters are saved as they are produced; sampling and evaluation continue where they stopped.
* `configs/grpo.yaml` caps training at 300 updates. TRL's default, three passes over the data, would take about 100 GPU-hours.
* TRL drops a group of answers when all of them earn the same, so an update takes longer as the model gets better. A GRPO run ends
  by itself after 5 updates in a row with at least 90% such groups, instead of keeping two GPUs waiting.
* A failed gate ends the spending.
