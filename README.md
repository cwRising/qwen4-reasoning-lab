# Qwen4 Reasoning Lab

[![tests](https://github.com/cwRising/qwen4-reasoning-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/cwRising/qwen4-reasoning-lab/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

An open, reproducible experiment on improving the reasoning of
[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) with **verifiable rewards**:
LoRA SFT on verifier-checked self-samples, then asynchronous GRPO (TRL `AsyncGRPOTrainer`), judged by
**paired statistics against the untouched base model** on public benchmarks
(GSM8K, MATH-500, ARC-Challenge, LogiQA).

The base model is already post-trained for reasoning, so the honest prior is that gains will be small
and may be zero. The project's value is a clean, falsifiable measurement - positive *or* negative -
plus reusable tooling. See [docs/research_plan.md](docs/research_plan.md).

## Status

> **No GPU run has happened yet and there are no results.** This repository currently contains the
> tested, CPU-verifiable parts of the pipeline and the (untested) GPU launch scripts.

| Component | State |
|---|---|
| Answer extraction (`\boxed{}`, reasoning-block splitting, truncated-thinking handling) | tested (CPU) |
| Rule-based verifiers (symbolic math via `math-verify`, multiple choice) | tested (CPU) |
| TRL-compatible reward functions (correctness + format) | tested (CPU) |
| Data normalisation, de-dup, **n-gram test decontamination**, stratified split | tested (CPU, synthetic rows) |
| Evaluation harness, bootstrap CI, paired comparison, exact McNemar | tested (CPU) |
| `evaluate.py`, `sample_rft.py`, `compare_results.py` end-to-end | tested against a fake OpenAI-compatible server |
| `prepare_data.py` (downloads real datasets) | **not yet run** (sandbox had no Hugging Face access) |
| `train_sft.py`, `train_grpo.py`, vLLM serve scripts | **not yet run on a GPU** - dry-run of data/reward checks only |
| Qwen4 reasoning tags / LoRA target modules / memory fit on 141 GB | **assumptions** - confirmed by [Gate 0](docs/gate0_smoke_test.md) |

Run the CPU suite: `pip install -e ".[test]" && pytest`.

## Design decisions (and why)

1. **Official test sets stay separate.** Train/val are drawn only from official *train* splits; each benchmark is
   evaluated on its own official test set, so numbers are comparable with published ones. Train rows that
   overlap a test problem (exact hash or 13-gram) are dropped.
2. **SFT uses rejection-sampled self-traces, not dataset solutions.** ARC and LogiQA contain only a label
   (no rationale), and GSM8K/MATH solutions are much terser than the model's native reasoning; SFT on them
   would teach a thinking model to reason *less*. Verified self-samples stay on-policy.
3. **Rewards are rule-based and hard to game.** 1.0/0.0 correctness from a symbolic verifier, only the last
   `\boxed{}` is graded, completions whose thinking never closes get 0, and the format reward is weighted 0.1.
4. **Noise is measured, not ignored.** On 500 problems a 2-3 point difference is inside sampling noise, so every
   comparison reports a paired bootstrap CI and an exact McNemar p-value.
5. **Compute is released in gated stages** with hard spend caps ([docs/compute_budget.md](docs/compute_budget.md)).

## Quickstart

```bash
pip install -e ".[test]" && pytest                 # CPU: verifiers, rewards, data hygiene, eval stats

# on a GPU box (see docs/gate0_smoke_test.md for the order and pass/fail criteria)
bash scripts/lium_setup.sh
python scripts/prepare_data.py
scripts/serve_vllm_eval.sh &                        # base model
python scripts/evaluate.py --model Qwen/Qwen4-35B-A3B --out results/base
python scripts/sample_rft.py --model Qwen/Qwen4-35B-A3B      # verified self-samples -> SFT data
python scripts/train_sft.py                          # LoRA SFT
scripts/serve_vllm_grpo.sh & python scripts/train_grpo.py    # async GRPO + LoRA (2 GPUs)
python scripts/compare_results.py --base results/base --tuned results/sft
```

## Layout

```
src/qwen4lab/   answers.py verifiers.py rewards.py prompts.py data.py rft.py evaluation.py budget.py
scripts/        prepare_data / evaluate / sample_rft / train_sft / train_grpo / compare_results,
                check_template + inspect_model (Gate-0 diagnostics), serve_vllm_*.sh, lium_setup.sh
configs/        data.yaml sft.yaml grpo.yaml
docs/           research_plan, compute_budget, gate0_smoke_test, lium_application
tests/          CPU tests incl. end-to-end CLI tests with a fake vLLM server
```

## Acknowledgements

GPU compute support from [Lium](https://lium.io) will be acknowledged here, in the Hugging Face model card
and in the final report if a grant is awarded. Built on Hugging Face TRL/PEFT/Transformers, vLLM and
[math-verify](https://github.com/huggingface/Math-Verify).

## License

Apache-2.0 (same as the base model). Datasets keep their own licenses - see [data/README.md](data/README.md).
