# The GRPO loop, run for real without a GPU

`scripts/train_grpo.py` ran unchanged on GitHub's free 4-core machines: TRL's `AsyncGRPOTrainer`, this repository's rewards and
checks, `configs/grpo.yaml`, a new LoRA adapter published to the server after every update, a checkpoint and the log at the end.
[The run](https://github.com/cwRising/qwen4-reasoning-lab/actions/runs/51507725784) is public.

Three things differ from the real training:

* **The model** is [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), in the direct mode.
* **The task** is adding two 2-digit numbers in at most 48 tokens. The model can add, but it often writes too much and is cut off,
  and then earns nothing. What it has to learn is a shorter right answer.
* **vLLM and FlashAttention**, which need a GPU, are replaced by CPU versions with the same interface
  (`scripts/cpu_vllm_standin.py`, `scripts/cpu_grpo_check.py`). They sample from the real model with the real adapter.

## Result

8 updates per run. *Before* is the first update, whose answers still come from the untouched model; *after* is the mean of the last two.

| Learning rate | Seed | Right, before | Right, after | Tokens, before | Tokens, after | Answers | Minutes | |
|--:|--:|--:|--:|--:|--:|--:|--:|:--|
| 2e-05 | 0 | 24% | 97% | 47 | 34 | 672 | 12 | [log](https://github.com/cwRising/qwen4-reasoning-lab/actions/runs/51507725784/job/159181396632), [data](lr2e-05-seed0/) |
| 2e-05 | 1 | 28% | 96% | 47 | 36 | 615 | 11 | [log](https://github.com/cwRising/qwen4-reasoning-lab/actions/runs/51507725784/job/159181396527), [data](lr2e-05-seed1/) |
| 2e-05 | 2 | 27% | 86% | 47 | 42 | 407 | 12 | [log](https://github.com/cwRising/qwen4-reasoning-lab/actions/runs/51507725784/job/159181396591), [data](lr2e-05-seed2/) |

In every run the share of right answers rose: from 24–28% before training to 86–97% after 8 updates, with answers of 34–42 instead of 47 tokens.

## What the first runs taught

The first seven runs were meant to take more updates and were stopped by hand:

| Learning rate | Seed | Planned | Right, update by update |
|--:|--:|--:|:--|
| 1e-4 | 0 | 40 | 27%, 93%, 96%, 98%, 99% |
| 1e-4 | 1 | 40 | 25%, 71%, 99%, 76%, 44% |
| 3e-4 | 0 | 40 | 28%, 98% |
| 3e-4 | 1 | 40 | 28%, 78% |
| 2e-5 | 0 | 12 | 23%, 53%, 54%, 91%, 85%, 94%, 97%, 98% |
| 2e-5 | 1 | 12 | 34%, 53%, 60%, 84%, 89%, 98%, 91%, 96% |
| 2e-5 | 2 | 12 | 31%, 42%, 52%, 79%, 69%, 92%, 98%, 98% |

TRL drops a group when all 8 answers earn the same. Once nearly every answer was right, so were nearly all groups, and an update
waited up to 8 minutes for a mixed one. One run at 1e-4 also went too far: its answers shrank to 14 tokens and were wrong more often.
So this check learns slowly and ends early, and `scripts/train_grpo.py` ends a run once at least 90% of the groups have been dropped
for 5 updates in a row. On two rented GPUs, that waiting would have cost money. Logs:
[1e-4 and 3e-4](https://github.com/cwRising/qwen4-reasoning-lab/actions/runs/51494452312),
[2e-5](https://github.com/cwRising/qwen4-reasoning-lab/actions/runs/51504658556).

## What it shows

It shows that rollouts, rewards, loss, adapter updates, checkpoints and logging work together, and that the reward goes up. It says
nothing about how well Qwen4 will learn.

## Repeat it

```bash
pip install torch==2.15.0 transformers==5.27.1 trl==1.20.0 peft datasets aiohttp xgrammar tiktoken -e ".[test]"
```

```bash
python scripts/cpu_grpo_check.py --out runs/cpu-grpo
```

[`.github/workflows/training-check.yml`](../../.github/workflows/training-check.yml) repeats it whenever the training code changes.
