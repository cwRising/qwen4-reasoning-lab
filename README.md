<div align="center">

# Qwen4 Reasoning Lab

**A reproducible, statistically honest experiment in verifiable-reward fine-tuning of
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**

[![tests](https://github.com/cwRising/qwen4-reasoning-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/cwRising/qwen4-reasoning-lab/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![python](https://img.shields.io/badge/python-3.11%20(CI)-informational)
![c++](https://img.shields.io/badge/C%2B%2B-17-informational)
![status](https://img.shields.io/badge/status-CPU--verified%2C%20GPU%20runs%20pending-orange)

</div>

---

## Contents
[Why this exists](#why-this-exists) · [Status](#status) · [Method](#method) · [Evaluation protocol](#evaluation-protocol) ·
[Design decisions](#design-decisions-and-why) · [Native C++ accelerator](#native-c-accelerator) · [Quickstart](#quickstart) ·
[Repository layout](#repository-layout) · [Compute plan](#compute-plan) · [Roadmap](#roadmap) · [Limitations](#limitations-read-this) ·
[FAQ](#faq) · [References](#references) · [Acknowledgements](#acknowledgements)

## Why this exists

Fine-tuning recipes for reasoning models are usually reported as a single before/after number. That hides three problems:
benchmark **test-set leakage** through training data, **sampling noise** (a 2-3 point change on 500 problems is often
indistinguishable from chance), and **reward hacking** by rewards that are easy to satisfy without being right.

This project builds a small, fully open pipeline that treats those three problems as first-class engineering concerns,
and applies it to a recent, openly licensed mixture-of-experts model
(Qwen4-35B-A3B: ~35B main parameters, ~3.8B active per token, plus ~20.5B per-layer n-gram embedding parameters,
Apache-2.0).

**What is the contribution, concretely?** Not a new algorithm. It is (a) a clean, tested reference pipeline for
verifier-based SFT and async GRPO with LoRA on this model family, (b) an evaluation protocol with paired statistics
that can say "no significant change" and mean it, and (c) the published results - including null or negative ones -
once the GPU stages are run. The honest prior is that gains will be small: the base model is already post-trained for
reasoning. A well-measured null result is still useful to anyone planning the same compute spend.

## Status

> **No GPU run has happened yet and there are no results.** The CPU-verifiable parts are tested; the GPU launch
> scripts are written but unrun. The table below is kept deliberately blunt. Next step, which needs no GPU: the
> base-model baseline on all four test sets through a hosted API ([Gate 1a](docs/baseline_api.md)).

| Component | State |
|---|---|
| Answer extraction (`\boxed{}`, reasoning-block splitting, truncated-thinking handling) | tested (CPU) |
| Rule-based verifiers (symbolic math via `math-verify`, strict multiple choice) | tested (CPU) |
| TRL-compatible reward functions (correctness + format) | tested (CPU) |
| Data normalisation, de-dup, **n-gram test decontamination**, stratified split | tested (CPU, synthetic rows) |
| Official test sets from sha256-pinned upstream files (`fetch_eval_sets.py`) | **run**: GSM8K 1,319, MATH-500 500, ARC-Challenge 1,172, LogiQA 651 problems, none skipped |
| **C++17 n-gram accelerator** | tested: equals pure Python on random data, C++ unit tests under ASan+UBSan, 6.2-6.7x faster on 1 core (synthetic text) |
| Evaluation harness, bootstrap CI, paired comparison, exact McNemar | tested (CPU) |
| `evaluate.py`, `sample_rft.py`, `compare_results.py` end to end | tested against a fake OpenAI-compatible server |
| `evaluate.py` against a hosted API (key from env, never saved; separate reasoning field; provider pinning; `--resume`) | tested against a fake hosted API; **real run pending** ([Gate 1a](docs/baseline_api.md)) |
| `prepare_data.py` (downloads real datasets) | **not yet run** (author's sandbox had no Hugging Face access) |
| `train_sft.py`, `train_grpo.py`, vLLM serve scripts | **not yet run on a GPU** - only data/reward dry-runs |
| Qwen4 reasoning tags, LoRA target modules, memory fit on 141 GB | **assumptions** - confirmed by [Gate 0](docs/gate0_smoke_test.md) |

## Method

```mermaid
flowchart LR
    D[(Public datasets)] --> P["prepare_data<br/>normalise - dedup - 13-gram decontaminate"]
    P --> TR[train + val<br/>official train splits only]
    P --> TE[(official test sets<br/>GSM8K - MATH-500 - ARC-C - LogiQA)]
    TR --> S["sample_rft<br/>base model + rule-based verifier"]
    S --> SFT["LoRA SFT<br/>verified self-traces"]
    TR --> G["Async GRPO + LoRA<br/>rule-based rewards"]
    TE --> EB[evaluate: base]
    TE --> ES[evaluate: SFT arm]
    TE --> EG[evaluate: GRPO arm]
    SFT --> ES
    G --> EG
    EB --> C["compare_results<br/>paired bootstrap CI + exact McNemar"]
    ES --> C
    EG --> C
```

Three independent arms are compared against the same untouched base model:

1. **Base** - the released model, evaluated with exactly the same serving flags and prompts.
2. **SFT arm** - LoRA fine-tuning on the model's *own* reasoning traces that a rule-based verifier accepted
   (rejection-sampling fine-tuning). This is on-policy data, so it can reinforce correct behaviour without changing
   reasoning style.
3. **GRPO arm** - asynchronous GRPO with LoRA (TRL `AsyncGRPOTrainer`): vLLM samples a group of answers per
   problem, a verifier scores them 1/0, and relative rewards within the group update the adapter. Only the small LoRA
   adapter is synced to the inference server.

Stacking SFT -> GRPO is intentionally *not* in the first iteration; see [Roadmap](#roadmap).

### Reward design
* **Correctness** - 1.0 / 0.0 from a symbolic verifier ([math-verify](https://github.com/huggingface/Math-Verify)) for
  math, strict letter matching for multiple choice. No partial credit for "close" answers.
* **Only the last `\boxed{}` is graded**, so a stray correct number in the reasoning earns nothing.
* **Truncated thinking scores 0** on every reward, even if a `\boxed{}` appears inside the unfinished reasoning.
* **Format reward is weighted 0.1** so it cannot dominate, and `B and C` / `the answer is B` are *not* valid choices.

## Evaluation protocol

| Rule | Reason |
|---|---|
| Each benchmark is scored on its **official test set**, separately | numbers stay comparable with published results |
| Train/val come **only from official train splits**; train rows sharing a problem hash or any **13-gram** with a test problem are dropped | no leakage through training data |
| Base and tuned models are served with **identical flags and prompts** | removes serving-side confounders |
| Per-problem scores are compared **paired**; report bootstrap 95% CI on the difference and exact McNemar p | a 500-problem set cannot resolve a 2-point change without it |
| **Checkpoints are chosen on the validation split only** | no selection on test |
| All four benchmarks are always reported, including regressions, plus format rate, truncation rate and mean completion tokens | gains bought with longer or broken outputs are visible |
| Null and negative results are published | the point is the measurement |

**Hypotheses** (full text in [docs/research_plan.md](docs/research_plan.md)): H1 the SFT arm improves at least one benchmark
with no regression above 1 point; H2 the GRPO arm does under the same criteria; H0 neither is distinguishable from noise.
Fixed "+N points" targets are deliberately *not* promised - if the Gate-1 baseline shows a benchmark is already saturated,
it becomes a regression guard instead of a target.

## Design decisions (and why)

1. **Official test sets stay separate** - and leakage is checked mechanically, not assumed.
2. **SFT uses self-generated verified traces, not dataset solutions.** ARC and LogiQA contain only a label, and
   GSM8K/MATH solutions are far terser than the model's native reasoning; SFT on them would teach a thinking model to
   reason *less*.
3. **Rewards are rule-based and hard to game** (see above) - no LLM judge, no learned reward model.
4. **Noise is measured, not ignored** - every comparison carries an interval and a p-value.
5. **Compute is released in gated stages** with hard spend caps ([docs/compute_budget.md](docs/compute_budget.md)); a failed
   gate stops the run instead of consuming the remaining credit.
6. **Assumptions are labelled and have a verification step** rather than being baked in silently
   (`scripts/check_template.py`, `scripts/inspect_model.py`, `train_grpo.py` prints every config key the installed TRL ignores).

## Native C++ accelerator

Test-set decontamination compares every training problem against every n-gram of every test problem; on large
training pools this is the slowest CPU step. `csrc/ngram_overlap.cpp` implements it in C++17: word hashing, an O(1)
rolling polynomial n-gram hash, an open-addressing hash set, and optional multithreading, exposed through a plain
C ABI and loaded with `ctypes` (no pybind11 dependency). If the library is not built, `qwen4lab.fastngram` silently falls
back to pure Python with identical results.

* **Correctness:** hash collisions can only create a spurious "overlap" (a training row dropped needlessly), never a
  missed leak. Randomised tests assert the native flags equal the pure-Python flags exactly.
* **Memory safety:** standalone C++ tests run under AddressSanitizer + UndefinedBehaviorSanitizer (`make -C csrc test`).
* **Speed (measured, `scripts/bench_decontam.py`):** on one CPU core with synthetic text, 6.7x (100k train x 3k test)
  and 6.2x (300k train x 10k test) faster than pure Python. Multi-core scaling is implemented but **not yet measured**.

```bash
bash scripts/build_native.sh && python scripts/bench_decontam.py
```

## Quickstart

```bash
pip install -e ".[test]"
bash scripts/build_native.sh          # optional C++ accelerator
make -C csrc test                      # optional: C++ tests under sanitizers
pytest                                 # CPU suite

# on a GPU box - follow docs/gate0_smoke_test.md for order and pass/fail criteria
bash scripts/lium_setup.sh
python scripts/prepare_data.py
scripts/serve_vllm_eval.sh &                                   # base model
python scripts/evaluate.py --model Qwen/Qwen4-35B-A3B --out results/base
python scripts/sample_rft.py --model Qwen/Qwen4-35B-A3B        # verified self-samples -> SFT data
python scripts/train_sft.py                                    # LoRA SFT
scripts/serve_vllm_grpo.sh & python scripts/train_grpo.py      # async GRPO + LoRA (2 GPUs)
python scripts/compare_results.py --base results/base --tuned results/sft
```

Baseline without a GPU (hosted API, a few dollars): see [docs/baseline_api.md](docs/baseline_api.md).

```bash
python scripts/fetch_eval_sets.py                              # the four official test sets, no Hugging Face needed
python scripts/evaluate.py --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY \
  --model qwen/qwen4-35b-a3b --reasoning-effort "" --extra-body '{"reasoning": {"effort": "high"}}' \
  --concurrency 8 --max-retries 6 --out results/baseline-api  # add --resume to retry failed requests
python scripts/results_table.py results/baseline-api           # markdown table for the README
```

## Repository layout

```
csrc/           ngram_overlap.cpp (C++17 accelerator), test_ngram_overlap.cpp (sanitizer tests), Makefile
src/qwen4lab/   answers  verifiers  rewards  prompts  data  rft  evaluation  openai_compat  fastngram  budget
scripts/        prepare_data  fetch_eval_sets  evaluate  sample_rft  train_sft  train_grpo  compare_results  results_table
                bench_decontam
                check_template  inspect_model            <- Gate-0 diagnostics (CPU)
                serve_vllm_eval.sh  serve_vllm_grpo.sh  lium_setup.sh  build_native.sh
configs/        data.yaml  sft.yaml  grpo.yaml
docs/           research_plan  compute_budget  baseline_api  gate0_smoke_test  lium_application
tests/          unit tests + end-to-end CLI tests against a fake vLLM server
```

## Compute plan

The BF16 policy is roughly 114 GB (56.8B parameters), so training needs H200-class memory: one GPU serves rollouts
with vLLM while a second trains the LoRA adapter, the same topology as the official Hugging Face/TRL Qwen4 example.
The budget (about 185 GPU-hours, $690-$1,066 depending on the H200 price at the time) is released in stages with hard caps;
at the top of the observed price range the full plan does not fit $1,000, so GRPO scope shrinks first.
Details and the price-sensitivity table: [docs/compute_budget.md](docs/compute_budget.md).

## Roadmap

- [x] **v0.1** - tested CPU core, C++ accelerator, evaluation/RFT tooling, launch scripts, documentation
- [ ] **Gate 1a** - base-model scores with CIs on all four test sets through a hosted API, no GPU needed
  ([docs/baseline_api.md](docs/baseline_api.md))
- [ ] **Gate 0** - smoke test: confirm template tags, LoRA targets, memory fit, measured throughput
- [ ] **Gate 1** - base-model scores with confidence intervals on four benchmarks
- [ ] **Gate 2** - rejection sampling + LoRA SFT, validation-based checkpoint choice
- [ ] **Gate 3** - async GRPO arm
- [ ] **Gate 4** - paired comparison report and public adapters
- [ ] Later: stacked SFT -> GRPO; AIME as an *evaluation-only* set; difficulty-filtered RL prompts

## Limitations (read this)

* **No results yet** - nothing here shows the pipeline improves the model.
* The base model is already RL-post-trained; headroom on GSM8K in particular may be near zero.
* LoRA `all-linear` wraps `nn.Linear` layers only; if the routed experts are stored as fused tensors (unverified),
  they are not adapted.
* Qwen4-specific details (reasoning tags, chat-template handling of past reasoning) are assumed until Gate 0.
* The pipeline needs a vLLM build with Qwen4 support and a recent TRL; versions move quickly.
* Rule-based verifiers cannot grade proofs or free-form answers; the benchmarks are chosen to avoid that.
* Dataset labels can contain errors; "verified" in the data schema means *machine-checkable*, not *correct*.

## FAQ

**Why LoRA instead of full fine-tuning?** The full BF16 model does not leave room for optimizer state on a single 141 GB
GPU, and for policy-gradient RL a small adapter has been argued to be sufficient (see references).

**Why not train on dataset solutions?** See design decision 2.

**Why paired statistics?** The same problems are answered by both models, so differences are far less noisy than comparing
two independent accuracies - and McNemar gives an exact test on the discordant problems.

**Why a C++ module in a Python ML project?** Decontamination is a pure CPU hot loop over strings; it is the one place
where native code gives a measurable (and tested) benefit. There is deliberately no GPU kernel here: none is needed
for this method, and an unverifiable kernel would only add risk.

**Can I reuse the verifiers and reward functions with another model?** Yes - `qwen4lab.rewards.make_rewards` takes the
reasoning-tag format as a parameter and follows TRL's reward-function signature.

## References

* TRL `AsyncGRPOTrainer` and its LoRA support - [docs](https://huggingface.co/docs/trl/en/async_grpo_trainer),
  [Async GRPO with LoRA across HF Jobs](https://huggingface.co/blog/asyncgrpo-lora-hfjobs)
* [Welcome Qwen 4](https://huggingface.co/blog/qwen4) (Hugging Face) - architecture, serving recipes, TRL example
* GRPO: [DeepSeekMath](https://huggingface.co/papers/2402.03300)
* [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) (Thinking Machines)
* [Defeating the Training-Inference Mismatch via FP16](https://huggingface.co/papers/2510.26788)
* [Math-Verify](https://github.com/huggingface/Math-Verify)

## Acknowledgements

GPU compute support from [Lium](https://lium.io) will be acknowledged here, in the Hugging Face model card and in the
final report if a grant is awarded. Built on Hugging Face TRL / PEFT / Transformers, vLLM and math-verify.
No company sponsors this project at present.

## License

Apache-2.0 (same as the base model). Datasets keep their own licenses - see [data/README.md](data/README.md).
