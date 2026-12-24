<div align="center">

<img src="assets/banner.svg" width="100%" alt="Qwen4 Reasoning Lab: verifiable-reward fine-tuning of Qwen4-35B-A3B, measured with paired statistics and audited graders">

[![tests](https://github.com/cwRising/qwen4-reasoning-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/cwRising/qwen4-reasoning-lab/actions/workflows/tests.yml)
[![training check](https://github.com/cwRising/qwen4-reasoning-lab/actions/workflows/training-check.yml/badge.svg)](https://github.com/cwRising/qwen4-reasoning-lab/actions/workflows/training-check.yml)
[![grader audit](https://img.shields.io/badge/grader%20audit-44%2C986%20of%2044%2C986-2ea44f)](results/verifier-audit/RESULTS.md)
[![test-set overlap](https://img.shields.io/badge/test--set%20overlap-206%20rows%20removed-2ea44f)](results/data-audit/summary.json)
[![model](https://img.shields.io/badge/model-Qwen4--35B--A3B-7c3aed)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![license](https://img.shields.io/badge/license-Apache--2.0-0969da)](LICENSE)

**[Results](#results)** &nbsp;·&nbsp; **[Checks](#checked-before-any-training)** &nbsp;·&nbsp; **[Method](#method)** &nbsp;·&nbsp; **[Reproduce](#reproduce)** &nbsp;·&nbsp; **[Plan and budget](#plan-and-budget)** &nbsp;·&nbsp; **[Limitations](#limitations)**

</div>

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) can think before it answers, or answer directly. **How much accuracy does
thinking add, and can it be trained into the direct answers with rewards that a program can check?** This project measures the gap
on four official test sets, trains two LoRA adapters to close it, and compares both with the untouched model. One adapter learns
from the model's own verified answers (SFT), the other from right-or-wrong rewards (async GRPO).

Fine-tuning results are easy to get wrong: test problems leak into the training data, the grader makes mistakes, or the gain is
noise. Here each of the three is measured first.

| 3,642 | 44,986 | 206 | 1.3 points |
|:-:|:-:|:-:|:-:|
| <sub>problems from four official test sets</sub> | <sub>answers with a known verdict, all graded correctly</sub> | <sub>training rows that overlap a test set, removed</sub> | <sub>smallest gain the test sets can show together</sub>[^flips] |

<!-- status:start -->
> [!NOTE]
> **Status.** The evaluation works end to end on the real model: 72 answers so far, on a CPU. The baseline on all 3,642 problems
> waits for a GPU and is [one click away](#reproduce). Qwen4 has not been trained yet.
<!-- status:end -->

## Results

<!-- results:start -->
### First run on the real model

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/answers-dark.svg">
  <img src="assets/figures/answers-light.svg" width="100%" alt="Tokens written per answer, one mark per answer, right or wrong. GSM8K: 12 of 12 right when thinking, mean 240 tokens; 12 of 12 when answering directly, mean 246. MATH-500: 11 of 12 right when thinking, mean 1337 tokens; 11 of 12 when answering directly, mean 792. ARC-Challenge: 12 of 12 right when thinking, mean 138 tokens; 12 of 12 when answering directly, mean 194.">
</picture>
</p>

A 2-bit build of the released model runs on a 4-core CPU. It answered the first 12 problems of three test sets in both modes: **35 of 36 right when thinking, 35 of 36 when answering directly**, no failed request,
71 of 72 answers in the required format. Both missed the same MATH-500 problem: the direct answer was wrong, and the
thought reached the limit of 8,192 tokens. Direct answers were not shorter (median 264 tokens against 227): without thinking, the
model writes its steps into the answer. Every answer with its score: [thinking](results/cpu-smoke/), [direct](results/cpu-smoke-nothink/).

This shows that the pipeline works on the real model. It is not the baseline: with 12 problems, even a perfect score is compatible
with a true accuracy of 76%. LogiQA is left to the GPU: its first answers ran to about 2,000 tokens, too slow for this CPU.

### Baseline on all 3,642 problems

Waits for a GPU. [One click](#reproduce) rents an H100 on Lium for at most $10, runs both modes, recomputes every number from the raw
answers, and fills in this section, whatever it shows.
<!-- results:end -->

## Checked before any training

### The graders

[`audit_verifier.py`](scripts/audit_verifier.py) writes answers whose verdict is known for all 3,642 test problems: right ones in the
forms models use (`1,234`, `18.0`, `\dfrac`, `(B)`, `b`), and wrong ones that look right (last digit changed, another base, two
letters, the right answer only inside the thinking). All 44,986 now get the right verdict. The first run found two bugs: `.0000673`
passed for `.0000672`, and `52_9` for `52_8`. [Full audit](results/verifier-audit/RESULTS.md)

### The training data

A training row is dropped when it repeats a test problem or shares 13 consecutive words with one.

| Official training split | Rows | Same problem as a test set | Shares 13 words | Left after cleaning |
|:--|--:|--:|--:|--:|
| GSM8K | 7,473 | 0 | 4 | 7,469 |
| MATH | 7,500 | 1 | 171 | 7,316 |
| ARC-Challenge | 1,119 | 6 | 3 | 1,109 |
| LogiQA | 7,376 | 0 | 21 | 7,327 |

9,000 training and 1,000 validation problems are drawn from what is left. [Counts and dropped rows](results/data-audit/summary.json)

### What the test sets can show

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/resolution-dark.svg">
  <img src="assets/figures/resolution-light.svg" width="100%" alt="Smallest detectable gain against the share of problems whose verdict flips. At 8% flips: 1.3 points for all four test sets pooled, 2.2 for GSM8K, 2.4 for ARC-Challenge, 3.2 for LogiQA, 3.7 for MATH-500.">
</picture>
</p>

One benchmark alone cannot show a gain of one or two points. So the primary result is a single test over all four, fixed
before training; the four separate results are always shown, corrected for looking four times.
[Statistics](docs/statistics.md)

### The training code

Real TRL steps on a tiny random Qwen4 showed, on a CPU, what would have ruined a rented GPU run: with Qwen's own tokenizer, a
thought cut off mid-way with a guess in it **earned the full reward**; training data rendered with two `<think>` blocks; and the
default precision needs 227 GB. All fixed, and checked again on every start. [Details](docs/gate0_smoke_test.md)

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/grpo-cpu-dark.svg">
  <img src="assets/figures/grpo-cpu-light.svg" width="100%" alt="Share of right answers and tokens per answer at each of 8 training updates, one panel per random seed. In every run the share of right answers rose: from 24–28% before training to 86–97% after 8 updates, with answers of 34–42 instead of 47 tokens.">
</picture>
</p>

The whole GRPO loop has run for real, on GitHub's free machines: TRL's async trainer, this repository's rewards, and a new adapter sent
to the server after every update. The task was adding two numbers in at most 48 tokens. In three runs, Qwen3-0.6B got
**24–28% right before training and 86–97% after 8 updates**. This checks the code and says nothing about
Qwen4. [All runs](results/cpu-grpo/README.md), also the first ones, which got stuck once there was nothing left to learn; training now
ends by itself when that happens.

## Method

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/method-dark.svg">
  <img src="assets/figures/method-light.svg" width="100%" alt="Four steps. 1, clean: official training splits without the problems that overlap a test set; 9,000 to train on, 1,000 to validate on. 2, sample: the untouched model answers every problem 4 times and a program checks each answer. 3, two adapters: SFT learns from the answers that were right; async GRPO gets 1 for right and 0 for wrong, 8 answers per problem. 4, compare: pick the checkpoint on validation, then compare each of 3,642 test problems with the untouched model.">
</picture>
</p>

* **The baseline decides what is trained.** If thinking is at least 3 points better, the direct mode learns to catch up. If the gap
  is smaller and thinking itself leaves room, thinking is trained. If accuracy has no room left, the target is length: the same
  right answers in fewer tokens. [Research plan](docs/research_plan.md)
* **SFT** uses only the model's own answers, and only those the program accepted. To train the direct mode, the thinking is removed
  and the answer that followed it is kept.
* **GRPO** gets the problems the model solves only sometimes: eight equal rewards teach nothing.
* **No language model judges anything.** Answers are compared as numbers, expressions
  ([math-verify](https://github.com/huggingface/Math-Verify)) or choice letters. Only the last `\boxed{}` after the thinking counts.
* **Accuracy is always shown with answer length**, because writing more is the easiest way to score higher.

## Reproduce

**On a CPU**: tests, test sets and grader audit, a few minutes each.

```bash
pip install -e ".[test]" && pytest
```

```bash
python scripts/fetch_eval_sets.py && python scripts/audit_verifier.py
```

**Baseline on Lium, one click.** Save an API key from [lium.io/api-keys](https://lium.io/api-keys) as the repository secret
`LIUM_API_KEY`, then **Actions → GPU baseline on Lium → Run workflow**. It rents one H100 for at most $10, commits the results, and
always removes the machine.

**Baseline on any GPU with 80 GB:**

```bash
bash scripts/gpu_baseline.sh
```

**Baseline on Modal** (keeps running when the starting machine goes away; `status` and `fetch` bring the results back):

```bash
pip install modal==1.7.1 && modal deploy scripts/modal_baseline.py && python scripts/modal_baseline.py start
```

**Baseline through a hosted API:** [docs/baseline_api.md](docs/baseline_api.md)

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

Start with the [checks on two GPUs](docs/gate0_smoke_test.md).
</details>

## Plan and budget

About **120 H200 GPU-hours** (\$449 to \$694 at Lium's prices), after the baseline. A stage that fails its check ends the spending.

| Stage | Passes when | H200 hours |
|:--|:--|--:|
| **1. Baseline** | all 3,642 problems scored in both modes, every number recomputed from the raw answers | none: one H100, at most $10 |
| **2. Sampling and SFT** | the chosen checkpoint is at least as good as the untouched model on validation | 31 |
| **3. Async GRPO** | the reward rises, and the same holds on validation | 43 |
| **4. Comparison** | three models, 8 answers per problem; report, adapters and all answers published | 22 |
| Reserve, 25% | | 24 |

[How the hours are derived](docs/compute_budget.md)

## Limitations

* Qwen4 has not been trained yet, so nothing here shows that training helps. The CPU run used a 2-bit build, which may behave
  differently from the released weights.
* The model may be too good for these benchmarks when it thinks: it scores
  [95.3% on AIME 2025](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF). Training then aims for shorter answers.
* LoRA adapts attention and the shared expert. The 256 routed experts and the n-gram table stay as they are.
* Rule-based graders cannot judge proofs or free text, and the labels of the datasets are sometimes wrong.

## More

<details>
<summary><b>What is where</b></summary>
<br>

| | |
|:--|:--|
| [`src/qwen4lab/`](src/qwen4lab) | graders, rewards, data cleaning, statistics, evaluation, publish gate |
| [`scripts/`](scripts) | one script per step: fetch, audit, evaluate, verify, sample, train, select, compare, draw |
| [`csrc/`](csrc) | C++17 search for shared 13-word runs, over 6 times faster than Python, tested to give the same result |
| [`configs/`](configs) | data sources pinned to revisions, SFT and GRPO settings |
| [`results/`](results) | every published run, with all answers |
| [`docs/`](docs) | [research plan](docs/research_plan.md), [statistics](docs/statistics.md), [budget](docs/compute_budget.md), [checks before renting GPUs](docs/gate0_smoke_test.md), [publish gate](docs/run_audit.md) |
</details>

<details>
<summary><b>References</b></summary>
<br>

* Model: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Welcome Qwen4](https://huggingface.co/blog/qwen4)
* GRPO: [DeepSeekMath](https://huggingface.co/papers/2402.03300); TRL's
  [async GRPO trainer](https://huggingface.co/docs/trl/en/async_grpo_trainer) and its
  [LoRA walkthrough](https://huggingface.co/blog/asyncgrpo-lora-hfjobs)
* LoRA for reinforcement learning: [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
* Reporting we follow: [simpleRL-reason](https://github.com/hkust-nlp/simpleRL-reason) (baseline first),
  [open-r1](https://github.com/huggingface/open-r1) (reproduce the evaluation before training),
  [DeepScaleR](https://github.com/agentica-project/rllm) (publish the evaluation logs)
</details>

Built with TRL, PEFT, Transformers, vLLM and math-verify. No company sponsors this project. If [Lium](https://lium.io) grants compute
for it, that will be acknowledged here, in every model card and in the report.

Code: [Apache-2.0](LICENSE), like the model. The datasets keep [their own licences](data/README.md). To cite this repository:
[CITATION.cff](CITATION.cff).

[^flips]: With 80% power, when 8% of the problems flip between right and wrong from one model to the other.
