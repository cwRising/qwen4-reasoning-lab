<div align="center">

<img src="assets/banner.svg" width="100%" alt="Qwen4 Reasoning Lab: verifiable-reward fine-tuning of Qwen4-35B-A3B, measured with paired statistics and audited graders">

<br>

[![tests](https://github.com/cwRising/qwen4-reasoning-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/cwRising/qwen4-reasoning-lab/actions/workflows/tests.yml)
[![grader audit](https://img.shields.io/badge/grader%20audit-44%2C986%20%2F%2044%2C986-2ea44f)](results/verifier-audit/RESULTS.md)
[![benchmarks](https://img.shields.io/badge/benchmarks-4%20official%20test%20sets%20%C2%B7%203%2C642%20problems-0e7490)](#test-sets)
[![model](https://img.shields.io/badge/model-Qwen4--35B--A3B-7c3aed)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![python](https://img.shields.io/badge/python-3.10%2B-3776ab)
![c++](https://img.shields.io/badge/C%2B%2B-17-00599c)

**[Results](#results)** · **[Method](#method)** · **[Reproduce](#reproduce)** · **[Roadmap](#roadmap)** · **[Compute](#compute-plan)** · **[Citation](#citation)**

</div>

---

Fine-tuning results for reasoning models are usually reported as one before/after number. That number hides three
things: **test-set leakage** through training data, **sampling noise** (on 500 problems a 2-3 point change is often
indistinguishable from chance), and **grading errors** in the reward or the benchmark scorer. This project treats all
three as engineering problems with tests, and applies the pipeline to
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), an openly licensed mixture-of-experts model (~35B
parameters, ~3B active per token, plus ~20B n-gram embedding parameters; Apache-2.0).

| Problem | What the pipeline does | Evidence |
|---|---|---|
| **Leakage** | official test sets kept separate; train rows sharing an exact problem or any 13-gram with a test problem are dropped (C++17 accelerator, 6.2-6.7x faster than Python) | [`data.py`](src/qwen4lab/data.py), [`csrc/`](csrc/), randomised equivalence tests, ASan + UBSan |
| **Grading** | rule-based verifiers only (no LLM judge); only the last `\boxed{}` after the reasoning counts; numerals compared exactly | [grader audit](#grader-audit-cpu-real-test-sets): 44,986 of 44,986 expected verdicts; 2 bugs found and fixed |
| **Noise** | per-problem paired comparison: bootstrap 95% CI on the difference and an exact McNemar test | [`evaluation.py`](src/qwen4lab/evaluation.py), unit tests |
| **Provenance** | sha256-pinned test sets; every run records its arguments, git commit, packages, hardware and throughput | `results/*/summary.json`, `environment.json` |

## Results

### Base model (Gate 1)

<!-- results:start -->
> [!NOTE]
> **Pending its first GPU run — no baseline numbers exist yet.** The table below is the exact shape the
> [GPU baseline on Lium](.github/workflows/gpu-baseline-lium.yml) workflow fills in: it rents one H100, serves
> the base model with vLLM, scores all 3,642 problems, and writes the numbers here only after the run passes
> `scripts/verify_run.py`, with a figure of accuracy against thinking budget for each benchmark and every
> per-problem output in `results/baseline-gpu/`. On any other GPU machine: `bash scripts/gpu_baseline.sh`.
> Trained arms (Gates 2-3) will be added as further rows under the base row, never instead of it.

| Benchmark | Problems | Accuracy | 95% CI | Format OK | Hit token limit | Mean tokens |
|:--|--:|--:|:-:|--:|--:|--:|
| GSM8K | 1,319 | — | — | — | — | — |
| MATH-500 | 500 | — | — | — | — | — |
| ARC-Challenge | 1,172 | — | — | — | — | — |
| LogiQA | 651 | — | — | — | — | — |
<!-- results:end -->

#### Reproducing the baseline, and checking it

Like open-r1's reproduction of DeepSeek's published scores, the baseline exists to prove the evaluation
pipeline measures correctly before anything is trained. The exact commands are in [Reproduce](#reproduce);
every run publishes its full evaluation logs — one record per problem with the model's output, its score and
its token count — in `results/baseline-gpu/` (`samples_<benchmark>.jsonl`, `summary.json`, `environment.json`,
`RESULTS.md`), the same way DeepScaleR publishes its evaluation logs. Anyone can recompute the table from
those logs, and the pipeline itself must: `python scripts/verify_run.py results/baseline-gpu --data-dir
data/processed` recomputes every published number from the raw records, re-scores every output with the
project graders, checks the test-set hashes, and refuses publication if anything disagrees, if a benchmark is
missing, or if any request failed. See [docs/run_audit.md](docs/run_audit.md).

#### Expected baseline (estimate — not measured)

Until the run above lands, the only honest numbers are other people's. Published third-party evaluations of
Qwen4-35B-A3B variants (different checkpoints and protocols, so treat these as a sanity range, not a target)
report GSM8K around 91-96%, ARC-Challenge around 95%, and MATH-500 around 76% without extended thinking and
up to ~88% with it; no published LogiQA score was found.

| Benchmark | Problems | Expected accuracy | 95% CI half-width at that n | Expected mean output |
|---|---|---|---|---|
| GSM8K | 1,319 | 90-96% | about ±1.4 points | 1.5-3K tokens |
| MATH-500 | 500 | 74-88% (thinking budget) | about ±3.4 points | 3-7K tokens |
| ARC-Challenge | 1,172 | 94-97% | about ±1.2 points | 0.6-1.5K tokens |
| LogiQA | 651 | unknown (no published score) | about ±3.7 points | 1-2.6K tokens |

Reading of the estimate: GSM8K and ARC-Challenge are expected near saturation, so they act mainly as
regression guards; MATH-500 is where training has room to help, and its spread across published protocols
is exactly why the thinking budget is fixed and reported. Format rate is expected above 95% with the boxed
answer prompt; the truncation rate at the token cap is the main unknown and calibrates Gate 2/3 budgets.

Cost of replacing this estimate with a measurement: roughly 8M output tokens for all 3,642 problems at the
lengths above — about $1-3 on a hosted API at current Qwen4-35B-A3B prices, free but rate-limited on
NVIDIA NIM (40 requests/minute, so at least ~1.5 hours), or one H100 pod for about 2-3 hours on Lium
including model download and serving setup. The measured table replaces this section, whatever it shows.

#### Training curves (synthetic demo — not results)

<img src="assets/demo_training_curves.svg" width="100%" alt="Synthetic demo training curves: eight panels, four benchmarks under the SFT and GRPO arms, accuracy in purple and response length in orange">

**This figure is invented data, labelled synthetic in the image itself.** No training run has happened yet; it
fixes the reporting format in advance — one panel per benchmark and arm, training accuracy (purple, left) and
mean response length (orange, right) per step, the curves RL-reasoning papers report — and will be replaced at
Gate 3 by `scripts/plot_figures.py training` output from the real `trainer_state.json` files. Regenerate the
demo with `python scripts/make_demo_figure.py`. No number in it is a measurement.

### Grader audit (CPU, real test sets)

A score is only as good as its grader. [`scripts/audit_verifier.py`](scripts/audit_verifier.py) writes, for every
problem of the four test sets, completions whose verdict is known: the gold answer in the forms models use (inside a
sentence, `1,234`, `18.0`, `$18`, `\dfrac`, `(B)`, `\text{B}`, `b`, `B. option text`, and MATH-500's own reference
solutions), and wrong answers (off by one, x10, negated, last decimal digit changed, another base, another problem's
answer, every other choice letter, `B and C`, no `\boxed{}`, the answer only inside the reasoning, unfinished reasoning,
a correct box followed by a wrong one).

| Benchmark | Must be accepted | Accepted | Must be rejected | Rejected |
|:--|--:|--:|--:|--:|
| GSM8K | 5,405 | 100.00% | 10,552 | 100.00% |
| MATH-500 | 1,899 | 100.00% | 3,432 | 100.00% |
| ARC-Challenge | 5,860 | 100.00% | 9,375 | 100.00% |
| LogiQA | 3,255 | 100.00% | 5,208 | 100.00% |

The first run of the audit found two grader bugs, fixed before any model was scored: math-verify rounds to 6 decimal
places, so `.0000673` was accepted for `.0000672`; and `52_9` was accepted for `52_8` (a different base). Together they
accepted 7 wrong MATH-500 answers. Plain numerals are now compared exactly and bases must match.
Details: [`results/verifier-audit/`](results/verifier-audit/RESULTS.md).

### Test sets

Built by [`scripts/fetch_eval_sets.py`](scripts/fetch_eval_sets.py) from the original upstream releases, each file
checked against a pinned sha256 (no Hugging Face access needed), and normalised by the same code used for training data.

| Benchmark | Problems | Answer | Upstream file | sha256 |
|:--|--:|:--|:--|:--|
| GSM8K | 1,319 | number | `openai/grade-school-math` test.jsonl | `3730d312f6e3…` |
| MATH-500 | 500 | expression | `openai/prm800k` math_splits/test.jsonl | `35dc41080a36…` |
| ARC-Challenge | 1,172 | choice (3-5) | AI2 `ARC-V1-Feb2018` ARC-Challenge-Test.jsonl | `9fa8ffb3e3a1…` |
| LogiQA | 651 | choice (4) | `lgw863/LogiQA-dataset` Test.txt | `359acb78c378…` |

## Method

```mermaid
flowchart LR
    D[(Public datasets)] --> P["prepare_data<br/>normalise · dedup · 13-gram decontaminate"]
    P --> TR[train + val<br/>official train splits only]
    U[(sha256-pinned<br/>official test sets)] --> TE[GSM8K · MATH-500<br/>ARC-Challenge · LogiQA]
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

Three arms are compared against the same untouched base model, served with identical flags and prompts:

1. **Base**: the released model.
2. **SFT arm**: LoRA fine-tuning on the model's *own* reasoning traces that a rule-based verifier accepted
   (rejection-sampling fine-tuning). On-policy data reinforces correct behaviour without changing the reasoning style.
3. **GRPO arm**: asynchronous GRPO with LoRA (TRL `AsyncGRPOTrainer`). vLLM samples a group of answers per problem, a
   verifier scores each 1 or 0, and the relative rewards within the group update the adapter. Only the small adapter
   is synced to the inference server.

**Rewards.** Correctness is 1 or 0 from a symbolic verifier ([math-verify](https://github.com/huggingface/Math-Verify)
plus exact comparison of numerals) or strict choice-letter matching, with no partial credit. Only the last `\boxed{}` is
graded, unfinished reasoning scores 0 on every reward, and the format reward is weighted 0.1 so it cannot dominate.

## Evaluation protocol

| Rule | Reason |
|---|---|
| Each benchmark is scored on its **official test set**, separately | numbers stay comparable with published results |
| Train/val come **only from official train splits**; rows sharing a problem hash or any 13-gram with a test problem are dropped | no leakage through training data |
| Base and tuned models are served with **identical flags and prompts** (recorded in `environment.json`) | removes serving-side confounders |
| Per-problem scores are compared **paired**: bootstrap 95% CI on the difference and exact McNemar p | a 500-problem set cannot resolve a 2-point change without it |
| **Checkpoints are chosen on the validation split only** | no selection on test |
| All four benchmarks are always reported, with format, truncation and token-limit rates and mean completion length | gains bought with longer or broken outputs are visible |
| A run is published only once its request-error rate is 0; null and negative results are published | the point is the measurement |
| **A run is published only after `verify_run.py` recomputes it from its raw logs** | a generated table is only as honest as the file it was generated from |

**Hypotheses** ([research plan](docs/research_plan.md)): H1, the SFT arm improves at least one benchmark with no
regression above 1 point; H2, the GRPO arm does under the same criteria; H0, neither is distinguishable from noise.
No "+N points" target is promised: a benchmark the baseline shows to be saturated becomes a regression guard.

## Reproduce

**1. CPU checks** (any machine, a few minutes)

```bash
pip install -e ".[test]"
pytest                                  # unit + end-to-end tests (fake vLLM / fake hosted API / fake GPU)
python scripts/fetch_eval_sets.py       # the four official test sets, sha256-pinned
python scripts/audit_verifier.py        # grader audit -> results/verifier-audit/
```

**2. GPU baseline on Lium, one click.** Create an API key at [lium.io/api-keys](https://lium.io/api-keys) (ideally one
with a spend cap) and save it as the repository secret `LIUM_API_KEY`. Then **Actions > GPU baseline on Lium > Run
workflow**. The workflow picks the cheapest H100 with a CUDA 13 driver under your price cap, runs
[`scripts/gpu_baseline.sh`](scripts/gpu_baseline.sh), copies the results back, **always removes the pod**, and
commits `results/baseline-gpu/` and the table above. Before any number is quoted, the copied-back results
must pass `scripts/verify_run.py results/baseline-gpu --data-dir data/processed`. Expect 2-3 GPU-hours; the
budget input caps the pod's lifetime.

**3. Any GPU machine.** One command installs vLLM, builds the test sets, serves the model (BF16 on GPUs with at least
130 GB, the FP8 checkpoint on 80 GB), smoke-tests it, runs the baseline and records hardware and throughput:

```bash
bash scripts/gpu_baseline.sh            # LIMIT=50 for a quick partial run
python scripts/verify_run.py results/baseline-gpu --data-dir data/processed   # before quoting any number
```

**4. No GPU.** The same evaluation through a hosted API: [docs/baseline_api.md](docs/baseline_api.md).

<details>
<summary><b>Training arms (Gates 2-3)</b></summary>

```bash
python scripts/prepare_data.py                                 # train/val from official train splits, decontaminated
scripts/serve_vllm_eval.sh &                                   # base model
python scripts/sample_rft.py --model Qwen/Qwen4-35B-A3B        # verified self-samples -> SFT data
python scripts/train_sft.py                                    # LoRA SFT
scripts/serve_vllm_grpo.sh & python scripts/train_grpo.py      # async GRPO + LoRA (2 GPUs)
python scripts/compare_results.py --base results/baseline-gpu --tuned results/sft
python scripts/plot_figures.py training outputs/grpo/trainer_state.json --labels GRPO \
    --out results/grpo/training_curves.png                     # accuracy and response length per training step
```

Follow [docs/gate0_smoke_test.md](docs/gate0_smoke_test.md) for the order and the pass/fail criteria.
</details>

## Repository layout

```
src/qwen4lab/   answers · verifiers · rewards · prompts · data · rft · evaluation · openai_compat · fastngram · budget · run_audit
scripts/        fetch_eval_sets · audit_verifier · gpu_baseline.sh · evaluate · verify_run · make_demo_run · make_demo_figure
                results_table · update_readme_results
                plot_figures
                prepare_data · sample_rft · train_sft · train_grpo · compare_results · bench_decontam
                serve_vllm_eval.sh · serve_vllm_grpo.sh · check_template · inspect_model · lium_setup.sh
csrc/           ngram_overlap.cpp (C++17 accelerator), sanitizer tests, Makefile
configs/        data.yaml · sft.yaml · grpo.yaml
results/        verifier-audit/ (now) · baseline-gpu/ (Gate 1) · sft/ · grpo/
docs/           research_plan · compute_budget · baseline_api · gate0_smoke_test · lium_application · run_audit
.github/        tests.yml (CI) · gpu-baseline-lium.yml (one-click GPU baseline)
```

## Roadmap

- [x] **v0.1**: tested CPU core, C++ accelerator, evaluation and RFT tooling, launch scripts
- [x] **Data and grading**: test sets from sha256-pinned upstream files; grader audit on all 3,642 problems (2 bugs fixed)
- [x] **Automation**: one-command GPU baseline and one-click Lium workflow, tested end to end against a stand-in GPU;
  a publish gate (`verify_run.py`) recomputes every run from its raw logs before any number reaches this page
- [ ] **Gates 0 + 1**: base-model scores with CIs on the four benchmarks; measured throughput replaces the budget estimates
- [ ] **Gate 2**: rejection sampling + LoRA SFT, checkpoint chosen on validation
- [ ] **Gate 3**: async GRPO arm, with training curves (accuracy and response length per step)
- [ ] **Gate 4**: paired comparison report, public adapters and model cards
- [ ] Later: stacked SFT -> GRPO; AIME as an evaluation-only set; difficulty-filtered RL prompts

## Compute plan

The BF16 policy is about 114 GB, so training uses H200-class memory: one GPU serves rollouts with vLLM while a second
trains the LoRA adapter (the topology of the official Hugging Face/TRL Qwen4 example). Evaluation fits one 80 GB H100
with the FP8 checkpoint. The plan is about 185 GPU-hours, released in gated stages with hard spend caps; a failed gate
stops the run. Prices, stages and the sensitivity table: [docs/compute_budget.md](docs/compute_budget.md).

## Limitations

* **No GPU run has happened yet.** The grader audit, test sets and tests above are measured; the model's own scores are
  not, and nothing here shows yet that training improves the model.
* The base model is already RL-post-trained; headroom on GSM8K in particular may be close to zero.
* LoRA `all-linear` wraps `nn.Linear` layers only; if the routed experts are stored as fused tensors, they are not adapted.
* The released vLLM (0.35.0) loads Qwen4 but lacks its reasoning parser; the scripts fall back to the Qwen3 parser (same
  `<think>` tags) and record which one served each run.
* Rule-based verifiers cannot grade proofs or free-form answers; the benchmarks are chosen to avoid both. Dataset labels
  can be wrong; "verified" in the data schema means *machine-checkable*, not *correct*.

<details>
<summary><b>Design decisions</b></summary>

1. **Official test sets stay separate**, and leakage is checked mechanically, not assumed.
2. **SFT uses self-generated verified traces, not dataset solutions.** ARC and LogiQA contain only a label, and GSM8K/MATH
   solutions are far terser than the model's native reasoning; SFT on them would teach a thinking model to reason less.
3. **Rewards are rule-based and hard to game**: no LLM judge, no learned reward model.
4. **Noise is measured, not ignored**: every comparison carries an interval and a p-value.
5. **Compute is released in gated stages** with hard caps; a failed gate stops the run instead of using the remaining credit.
6. **Assumptions are labelled and have a verification step** (`check_template.py`, `inspect_model.py`, the smoke test in
   `gpu_baseline.sh`, and `train_grpo.py` printing every config key the installed TRL ignores).
</details>

<details>
<summary><b>FAQ</b></summary>

**Why LoRA instead of full fine-tuning?** The BF16 model leaves no room for optimizer state on a single 141 GB GPU, and
for policy-gradient RL a small adapter has been argued to be sufficient (see references).

**Why paired statistics?** Both models answer the same problems, so per-problem differences are far less noisy than two
independent accuracies, and McNemar gives an exact test on the problems where they disagree.

**Why a C++ module in a Python ML project?** Decontamination is a pure CPU loop over strings, the one place where native
code gives a measured benefit. There is deliberately no GPU kernel: none is needed for this method.

**Can I reuse the verifiers and rewards with another model?** Yes: `qwen4lab.rewards.make_rewards` takes the reasoning
tags as a parameter and follows TRL's reward-function signature.
</details>

<details>
<summary><b>References</b></summary>

* TRL `AsyncGRPOTrainer` and its LoRA support: [docs](https://huggingface.co/docs/trl/en/async_grpo_trainer),
  [Async GRPO with LoRA across HF Jobs](https://huggingface.co/blog/asyncgrpo-lora-hfjobs)
* [Welcome Qwen 4](https://huggingface.co/blog/qwen4) (Hugging Face): architecture, serving recipes, TRL example
* GRPO: [DeepSeekMath](https://huggingface.co/papers/2402.03300)
* [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) (Thinking Machines)
* [Defeating the Training-Inference Mismatch via FP16](https://huggingface.co/papers/2510.26788)
* [Math-Verify](https://github.com/huggingface/Math-Verify)
* Evaluation-reporting precedents: [simpleRL-reason](https://github.com/hkust-nlp/simpleRL-reason)
  (baseline-first results table), [open-r1](https://github.com/huggingface/open-r1) (reproduce the
  evaluation before training, publish the command), [DeepScaleR / rllm](https://github.com/agentica-project/rllm)
  (full evaluation logs published with the scores)
</details>

## Citation

```bibtex
@software{qwen4_reasoning_lab_2026,
  title  = {Qwen4 Reasoning Lab: verifiable-reward fine-tuning of Qwen4-35B-A3B with paired statistics},
  author = {cwRising},
  year   = {2026},
  url    = {https://github.com/cwRising/qwen4-reasoning-lab}
}
```

## Acknowledgements

Built on Hugging Face TRL, PEFT and Transformers, vLLM and math-verify. GPU compute support from
[Lium](https://lium.io) will be acknowledged here, in every Hugging Face model card and in the final report if a grant
is awarded. No company sponsors this project at present.

## License

Apache-2.0, the same as the base model. Datasets keep their own licenses; see [data/README.md](data/README.md).
