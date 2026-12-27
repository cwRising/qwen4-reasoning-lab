<div align="center">

<img src="assets/banner.svg" width="100%" alt="Qwen4 Reasoning Lab: fine-tuning Qwen4-35B-A3B with verifiable rewards, measured with paired statistics and an audited grader">

[![grader audit](https://img.shields.io/badge/grader%20audit-44%2C986%20of%2044%2C986-2ea44f)](results/verifier-audit/RESULTS.md)
[![test-set overlap](https://img.shields.io/badge/test--set%20overlap-206%20rows%20removed-2ea44f)](results/data-audit/summary.json)
[![model](https://img.shields.io/badge/model-Qwen4--35B--A3B-7c3aed)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![license](https://img.shields.io/badge/license-Apache--2.0-0969da)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-model%20%26%20evals-ffcc4d)](https://huggingface.co/collections/fuchang33/qwen4-reasoning-lab-6b2ce522b6c4721f06d46955)

**[Quickstart](#quickstart)** &nbsp;·&nbsp; **[Artifacts](#artifacts-and-status)** &nbsp;·&nbsp; **[Design](#experimental-design)** &nbsp;·&nbsp; **[Audits](#pre-training-audits)** &nbsp;·&nbsp; **[Evaluation](#evaluation)** &nbsp;·&nbsp; **[Recipe](#training-recipe)** &nbsp;·&nbsp; **[Budget](#plan--budget)** &nbsp;·&nbsp; **[Limitations](#limitations--known-issues)**

English · [简体中文](README.zh-CN.md)

</div>

<!-- status:start -->
> **Research preview (`v0.1`): honest disclosure.** **No fine-tuned weights exist yet.** What is published today is the untouched
> [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) on 200 of 3,642 test problems, in both modes, on one A100-80GB (2026-12-24), a grader audit
> (`44,986 / 44,986`) and a training-data audit (`206` of `23,468` rows removed). On those 200 problems, thinking is **not clearly
> better** than answering directly (`+2.0` points, p = 0.454). See [Evaluation](#evaluation) and
> [Limitations](#limitations--known-issues).
<!-- status:end -->

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) can think before it answers, or answer directly.

**How much does thinking improve accuracy? Can a reward that a program checks automatically train that ability into direct answers?**

This project measures the gap between the two modes on four official benchmarks, trains two LoRA adapters to close it, and compares both against the untouched base model. One adapter learns from the model's own correct answers (SFT); the other learns from a right-or-wrong reward (async GRPO).

Fine-tuning results are easy to get wrong: test questions leak into training data, the grader marks correct answers wrong, or the claimed gain is just noise. All three are measured here first.

| 3,642 | 44,986 | 206 | 1.3 pp |
|:-:|:-:|:-:|:-:|
| <sub>test problems across four official benchmarks</sub> | <sub>answers with known correct verdicts, all graded correctly</sub> | <sub>training rows removed for overlapping with test sets</sub> | <sub>smallest gain the four test sets together can detect</sub>[^flips] |

## Quickstart

**Check the published numbers yourself**, on a CPU, in a few minutes. This downloads the official test sets, then regrades every
published answer and recomputes every number:

```bash
git clone <this repository> && cd qwen4-reasoning-lab
pip install -e ".[test]"
python scripts/fetch_eval_sets.py
python scripts/verify_run.py results/gpu-a100-limit50 --data-dir data/processed --allow-partial
```

**On CPU:** run the tests, download the evaluation sets, and audit the grader. Each takes a few minutes.

```bash
pip install -e ".[test]" && pytest
```

```bash
python scripts/fetch_eval_sets.py && python scripts/audit_verifier.py
```

**One-click baseline on Lium.** Create an API key at [lium.io/api-keys](https://lium.io/api-keys), store it as the repository secret `LIUM_API_KEY`, then click **Actions → GPU baseline on Lium → Run workflow**. It rents one H100, spends at most \$10, commits the results, and always deletes the machine.

**Baseline on any GPU with 80 GB of memory:**

```bash
bash scripts/gpu_baseline.sh
```

**Baseline on Modal** (keeps running after the machine that started it disconnects; use `status` and `fetch` to retrieve results):

```bash
pip install modal==1.7.1 && modal deploy scripts/modal_baseline.py && python scripts/modal_baseline.py start
```

**Baseline through a hosted API:** [docs/baseline_api.md](docs/baseline_api.md)

### Artifacts and status

| Artifact | Type | Status |
|:--|:--|:--|
| [Grader audit](results/verifier-audit/RESULTS.md) | 44,986 answers with a known verdict | Released |
| [Training-data audit](results/data-audit/summary.json) | 23,468 rows checked against the test sets | Released |
| [A100 run, thinking](results/gpu-a100-limit50/RESULTS.md) and [direct](results/gpu-a100-limit50-nothink/RESULTS.md) | every answer with its score | Released |
| [Evaluation dataset](https://huggingface.co/datasets/fuchang33/qwen4-reasoning-lab-evals) | the same answers, browsable on Hugging Face | Released |
| [GRPO loop check](results/cpu-grpo/README.md) | Qwen3-0.6B on two-digit additions | Released |
| Baseline on all 3,642 problems | `results/baseline-gpu/` | See the status at the top |
| SFT adapter | LoRA for Qwen4-35B-A3B, on [Hugging Face](https://huggingface.co/fuchang33/qwen4-reasoning-lab) | Planned (Gate 2) |
| Async GRPO adapter | LoRA for Qwen4-35B-A3B, on [Hugging Face](https://huggingface.co/fuchang33/qwen4-reasoning-lab) | Planned (Gate 3) |

## Experimental design

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/method-dark.svg">
  <img src="assets/figures/method-light.svg" width="100%" alt="Four steps. 1, cleaning: remove official training problems that duplicate test problems; 9,000 for training, 1,000 for validation. 2, sampling: the base model answers each problem 4 times, and a program checks every answer. 3, two adapters: SFT learns from correct answers; async GRPO gives 1 point for a correct answer and 0 for a wrong one, with 8 answers per problem. 4, comparison: pick checkpoints on validation, then compare each of the 3,642 test problems against the base model.">
</picture>
</p>

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/decision-en-dark.svg">
  <img src="assets/figures/decision-en-light.svg" width="100%" alt="Decision rule. If thinking beats direct answers by at least 3 points at baseline, train direct answers to catch up. If the gap is smaller and thinking still has room to improve, train thinking mode. If accuracy has no room left, change the target to length: the same accuracy with fewer tokens.">
</picture>
</p>

* **The baseline decides what to train.** If thinking is at least 3 points ahead, train direct answers to catch up. If the gap is smaller and thinking still has room to improve, train thinking mode. If accuracy has no room left, the target becomes length: the same accuracy with fewer tokens. [Research plan](docs/research_plan.md)
* **SFT** uses only the model's own answers, and only those the grader marks correct. When training direct answers, the thinking is removed and only the final answer is kept.
* **GRPO** uses only problems the model sometimes gets right and sometimes gets wrong. If all 8 answers score the same, there is nothing to learn.
* **No LLM judge.** Answers are compared as numbers, math expressions ([math-verify](https://github.com/huggingface/Math-Verify)), or option letters. Only the last `\boxed{}` after the thinking ends counts.
* **Accuracy is always reported together with answer length,** because writing longer is the easiest way to inflate a score.

## Pre-training audits

### Grader

[`audit_verifier.py`](scripts/audit_verifier.py) generates answers with known verdicts for all 3,642 test problems:

- **Correct forms:** the formats models commonly write, such as `1,234`, `18.0`, `\dfrac`, `(B)`, and `b`.
- **Plausible wrong answers:** the last digit changed, the wrong base, two options written at once, or the correct answer appearing only in the thinking.

All 44,986 answers are now graded correctly. [Full audit](results/verifier-audit/RESULTS.md)

### Training data

A training row is removed if it duplicates a test problem or shares 13 consecutive words with one.

| Official training set | Rows | Same as a test problem | 13 consecutive words shared | Remaining after cleaning |
|:--|--:|--:|--:|--:|
| GSM8K | 7,473 | 0 | 4 | 7,469 |
| MATH | 7,500 | 1 | 171 | 7,316 |
| ARC-Challenge | 1,119 | 6 | 3 | 1,109 |
| LogiQA | 7,376 | 0 | 21 | 7,327 |

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/cleaning-en-dark.svg">
  <img src="assets/figures/cleaning-en-light.svg" width="100%" alt="Training rows before and after cleaning for four official training sets. GSM8K loses 4 rows, MATH 184, ARC-Challenge 10, and LogiQA 49.">
</picture>
</p>

From what remains, 9,000 training problems and 1,000 validation problems are sampled. [Statistics and removed rows](results/data-audit/summary.json)

### How small a difference can the tests detect?

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/resolution-dark.svg">
  <img src="assets/figures/resolution-light.svg" width="100%" alt="Smallest detectable gain as a function of the share of problems whose verdict flips between two models. At an 8% flip rate: 1.3 points for the four sets combined, GSM8K 2.2, ARC-Challenge 2.4, LogiQA 3.2, MATH-500 3.7.">
</picture>
</p>

A single benchmark cannot detect a gain of one or two points. So the main result is one pre-specified test over the four sets combined. Per-set results are reported too, with multiple-comparison correction for looking at four results. [Statistics](docs/statistics.md)

### Training code

Real TRL training steps on a small, randomly initialized Qwen4, on a CPU, found problems that would have wasted a rented GPU
([details](docs/gate0_smoke_test.md)). All are fixed and checked again at every start:

- With Qwen's own tokenizer, a response cut off mid-thinking that had already guessed an answer **could still get full marks**.
- The training data contained two `<think>` tags.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/grpo-cpu-dark.svg">
  <img src="assets/figures/grpo-cpu-light.svg" width="100%" alt="Accuracy and mean answer length after each of 8 training updates, one small panel per random seed. Accuracy rose in every run: from 24–28% before training to 86–97% after 8 updates, and answers shrank from 47 tokens to 34–42.">
</picture>
</p>

The full GRPO training loop has run on GitHub's free machines: TRL's async trainer, this repository's reward function, and a new adapter sent to the inference server after every update. The task is adding two numbers within 48 tokens. Across three runs, Qwen3-0.6B's accuracy **rose from 24–28% before training to 86–97% after 8 updates**. This shows the training code works; it does not show Qwen4's results.

[All runs](results/cpu-grpo/README.md), including the earliest ones. Those stalled once the model had learned and there was nothing left to learn; training now ends automatically in that case.

## Evaluation

Every answer can also be browsed problem by problem on Hugging Face: [qwen4-reasoning-lab-evals](https://huggingface.co/datasets/fuchang33/qwen4-reasoning-lab-evals).

<!-- results:start -->
### Baseline on the first 50 problems of each benchmark

| Benchmark | Problems | Thinking | 95% CI | Tokens | Direct | 95% CI | Tokens |
|:--|--:|--:|:-:|--:|--:|:-:|--:|
| GSM8K | 50 | **96.0%** | 86.5 - 98.9 | 290 | **100.0%** | 92.9 - 100.0 | 238 |
| MATH-500 | 50 | **98.0%** | 89.5 - 99.6 | 951 | **96.0%** | 86.5 - 98.9 | 578 |
| ARC-Challenge | 50 | **100.0%** | 92.9 - 100.0 | 233 | **100.0%** | 92.9 - 100.0 | 148 |
| LogiQA | 50 | **86.0%** | 73.8 - 93.0 | 1,114 | **76.0%** | 62.6 - 85.7 | 989 |

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/ci-en-dark.svg">
  <img src="assets/figures/ci-en-light.svg" width="100%" alt="Accuracy on the first 50 problems of each benchmark, thinking and direct answers, with 95% confidence intervals. Intervals overlap on most benchmarks; on LogiQA thinking is higher, but the two intervals still overlap.">
</picture>
</p>

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/gpu-a100-limit50/accuracy_by_tokens-dark.svg">
  <img src="results/gpu-a100-limit50/accuracy_by_tokens-light.svg" width="100%" alt="Share of problems answered correctly within a given token budget, shown separately for each benchmark and mode">
</picture>
</p>

**Gain from thinking:** +2.0 percentage points across 200 problems (95% CI −2.0 to +6.0; exact McNemar test p = 0.454).

Base model, one answer per problem, up to 16,384 output tokens, run on 2026-12-24.

- **Thinking mode:** reasoning effort `high`, temperature 1.0, top-p 0.95, top-k 20.
- **Direct answer:** effort `off`, temperature 0.7, top-p 0.8, top-k 20.

**Hardware and environment:** 1× NVIDIA A100-SXM4-80GB (driver 610.43.02); weights `Qwen/Qwen4-35B-A3B-FP8`; vLLM 0.1.dev26393+gf247de72b, reasoning parser `qwen4`, KV cache at the vLLM default (model dtype). Evaluation took 4 minutes at 449 output tokens/s. Platform: Thunder Compute (A100XL).

> **This is a partial run:** only 200 of 3,642 problems. Across the four sets, thinking does not yet clearly beat direct answers; only LogiQA leans toward thinking. The training mode will be chosen according to the [research plan](docs/research_plan.md) once all problems are finished.

Per-answer results and scores: [`results/gpu-a100-limit50/`](results/gpu-a100-limit50/) · full table: [`RESULTS.md`](results/gpu-a100-limit50/RESULTS.md) · direct answers: [`results/gpu-a100-limit50-nothink/`](results/gpu-a100-limit50-nothink/)

This pipeline first ran on a real model using the 2-bit compressed version on CPU: [`results/cpu-smoke/`](results/cpu-smoke/)
<!-- results:end -->

### Output speed and cost by GPU

<p>
<picture>
  <img src="assets/gpu.png" width="100%" alt="Output tokens per second (left) and USD cost per million output tokens at GPU list price (right) for each GPU. B300 and B200 reach about 10,000 tokens/s, A100-80GB about 1,060, and L4 is slowest at about 344.">
</picture>
</p>

<!-- gpu:start -->
| GPU | Memory (peak / total) | Model load | Generation | Output speed (tokens/s) | vs A100-80GB | USD per 1M output tokens (list price) |
|:--|:-:|--:|--:|--:|--:|--:|
| B300 SXM6 AC | 266.5 / 269 GiB | 96 s | 9.5 s | **10,045** | 9.5× | $0.25 |
| B200 | 177.3 / 179 GiB | 78 s | 9.5 s | **10,020** | 9.5× | $0.21 |
| H100 80GB HBM3 | 78.3 / 80 GiB | 81 s | 21.6 s | **4,437** | 4.2× | $0.27 |
| H200 | 139.0 / 140 GiB | 85 s | 22.2 s | **4,321** | 4.1× | $0.32 |
| RTX PRO 6000 | 94.1 / 96 GiB | 107 s | 51.5 s | **1,864** | 1.8× | $0.51 |
| A100-SXM4-80GB | 78.2 / 80 GiB | 78 s | 90.7 s | **1,060** | 1.0× | $0.70 |
| A100-SXM4-40GB | 38.3 / 40 GiB | 107 s | 95.9 s | **996** | 0.9× | $0.61 |
| L40S | 43.3 / 45 GiB | 84 s | 104.1 s | **931** | 0.9× | $0.59 |
| A10 | 20.9 / 22 GiB | 90 s | 222.4 s | **432** | 0.4× | $0.64 |
| L4 | 20.9 / 22 GiB | 148 s | 281.8 s | **344** | 0.3× | $0.60 |

> Cost uses GPU list prices, without discounts or spot pricing. Speed ratios are relative to A100-SXM4-80GB at 1,060 tokens/s = 1.0×.
<!-- gpu:end -->

> **Read this table with care.** The model, the settings and the raw logs of this comparison are not in the repository yet, so it cannot
> be recomputed like the results above. Cards with less than 60 GB cannot hold the FP8 checkpoint of Qwen4-35B-A3B (60.2 GB), so the
> table does not show that model on every card.

## Training recipe

Planned settings, from [`configs/sft.yaml`](configs/sft.yaml) and [`configs/grpo.yaml`](configs/grpo.yaml). Neither run has started.

| | SFT | Async GRPO |
|:--|:--|:--|
| Learns from | the model's own answers that the grader accepted | reward 1.0 for a right answer, plus 0.1 for the format |
| Problems | those the trained mode does not always solve | those it solves only sometimes, 8 answers each |
| LoRA | rank 16, alpha 32, dropout 0.05 | rank 16, alpha 32, no dropout |
| Adapted layers | attention, linear attention, shared expert | the same |
| Learning rate | 5e-5, cosine | 1e-5 |
| Length | 1 epoch, up to 8,192 tokens per row | up to 300 updates, up to 4,096 tokens per answer |
| Hardware | 1x H200 | 2x H200: one generates, one trains |

<details>
<summary><b>Training (two H200s)</b></summary>
<br>

```bash
python scripts/prepare_data.py                                        # training and validation problems
scripts/serve_vllm_eval.sh &                                          # the untouched model
python scripts/sample_rft.py --model Qwen/Qwen4-35B-A3B --train-mode off
python scripts/train_sft.py
scripts/serve_vllm_grpo.sh & python scripts/train_grpo.py --train-mode off
python scripts/select_checkpoint.py outputs/grpo --reasoning-effort off   # on validation, with the adapters served
python scripts/evaluate.py --model <base model or chosen checkpoint> --reasoning-effort off --n-samples 8 --out results/<base or grpo>
python scripts/compare_results.py --base results/base --tuned results/grpo
```

Start with the [two-GPU check](docs/gate0_smoke_test.md).
</details>

## Plan & budget

After the baseline, roughly **97 H200 GPU-hours** are needed (about \$362 to \$559 at Lium prices). If any stage fails its check, stop spending.

**Prerequisite for requesting compute:** the stage 1 baseline must pass in full. That means all 3,642 problems evaluated in both modes, with every number recomputed from the raw answers. The status at the top says how far it is. Compute for the stages below is requested only after that.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/budget-en-dark.svg">
  <img src="assets/figures/budget-en-light.svg" width="100%" alt="H200 GPU-hour allocation, 97 hours in total: sampling and SFT 21 hours, async GRPO 42 hours, comparison 15 hours, reserve 19 hours.">
</picture>
</p>

| Stage | Pass condition | H200 hours |
|:--|:--|--:|
| **1. Baseline** | All 3,642 problems evaluated in both modes, every number recomputed from raw answers | Not counted: one H100, at most \$10 |
| **2. Sampling and SFT** | The selected checkpoint is no worse than the base model on validation | 21 |
| **3. Async GRPO** | Reward rises, and the rise holds on validation | 42 |
| **4. Comparison** | Three models, 8 answers per problem; public report, adapters, and all answers | 15 |
| Reserve, 25% | | 19 |

[How the hours were calculated](docs/compute_budget.md)

## Limitations & known issues

1. **No trained model yet.** Nothing here shows that training helps. Until the adapters are released, use the base model.
2. **Small samples decide little.** With 50 problems per benchmark, even a perfect score is compatible with a true accuracy of 93%.
   The status at the top says how many problems are scored.
3. **The model may be too strong for these test sets.** With thinking it scores
   [95.3% on AIME 2025](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF). Training then aims for shorter answers.
4. **Most weights stay frozen.** LoRA does not touch the 256 routed experts or the n-gram tables.
5. **Rule-based grading has limits.** It cannot judge proofs or free text, and the reference answers are sometimes wrong.
6. **CPU runs check the pipeline only.** They used a 2-bit build of Qwen4 or a different, small model.
7. **Not benchmarked:** code, tool use, long context, and languages other than English.

## Acknowledgements

The A100 run was made on [Thunder Compute](https://www.thundercompute.com). This project has no sponsor. If [Lium](https://lium.io)
provides compute, it will be acknowledged here, in every model card and in the reports.

Built with TRL, PEFT, Transformers, vLLM and math-verify. The structure of this page follows
[Tamaki-3B-Preview](https://huggingface.co/shima-ai/Tamaki-3B-Preview).

## Links

- **Base model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), and [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), which the A100 run served
- **Model page:** [`fuchang33/qwen4-reasoning-lab`](https://huggingface.co/fuchang33/qwen4-reasoning-lab)
- **Evaluation dataset:** [`fuchang33/qwen4-reasoning-lab-evals`](https://huggingface.co/datasets/fuchang33/qwen4-reasoning-lab-evals)
- **Documents:** [research plan](docs/research_plan.md), [statistics](docs/statistics.md), [budget](docs/compute_budget.md)

<details>
<summary><b>Repository layout</b></summary>
<br>

| | |
|:--|:--|
| [`src/qwen4lab/`](src/qwen4lab) | Grader, rewards, data cleaning, statistics, evaluation, pre-release audit |
| [`scripts/`](scripts) | One script per step: download, audit, evaluate, verify, sample, train, select, compare, plot |
| [`csrc/`](csrc) | C++17 search for 13 consecutive shared words; over 6× faster than Python, with identical test results |
| [`configs/`](configs) | Data sources, SFT and GRPO settings, pinned to specific versions |
| [`results/`](results) | Every public run and all of its answers |
| [`docs/`](docs) | [Research plan](docs/research_plan.md), [statistics](docs/statistics.md), [budget](docs/compute_budget.md), [checks before renting a GPU](docs/gate0_smoke_test.md), [pre-release audit](docs/run_audit.md) |
</details>

<details>
<summary><b>References</b></summary>
<br>

* Models: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Welcome Qwen4](https://huggingface.co/blog/qwen4)
* GRPO: [DeepSeekMath](https://huggingface.co/papers/2402.03300); TRL's [async GRPO trainer](https://huggingface.co/docs/trl/en/async_grpo_trainer) and its [LoRA tutorial](https://huggingface.co/blog/asyncgrpo-lora-hfjobs)
* RL with LoRA: [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
* Reporting practices we follow: [simpleRL-reason](https://github.com/hkust-nlp/simpleRL-reason) (baseline first), [open-r1](https://github.com/huggingface/open-r1) (reproduce evaluation before training), [DeepScaleR](https://github.com/agentica-project/rllm) (public evaluation logs)
</details>

Code: [Apache-2.0](LICENSE), the same as the model. Datasets keep [their own licenses](data/README.md). To cite this repository, see [CITATION.cff](CITATION.cff).

[^flips]: 80% statistical power, when 8% of problems flip between correct and incorrect across the two models.
