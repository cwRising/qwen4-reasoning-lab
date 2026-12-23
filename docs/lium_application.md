# Lium GPU credit application - paste-ready text

Form: https://lium.io/grants (sign in, link GitHub, add X handle). Lium states that there is no fixed amount, requests
are reviewed individually, granted credit expires within 90 days, and requests that publicly credit Lium are prioritised.
Replace the bracketed items before submitting.

**Re-application checklist** (the first request was declined because the repository did not yet show a working
baseline evaluation with results):
- [ ] Gate 1a done: `results/baseline-api/` committed with `summary.json`, `samples_*.jsonl` and `RESULTS.md`,
      request error rate 0 on all four benchmarks ([baseline_api.md](baseline_api.md)).
- [ ] README shows the baseline table in its first screen; the "no results" wording is gone.
- [ ] `docs/compute_budget.md` re-derived from the measured completion lengths.
- [ ] The GPU type in the form matches this text: the plan is H200, because the BF16 weights (~114 GB) do not fit
      in one 80 GB H100. If you request H100 instead, change the plan (and this text) to match.
- [ ] All bracketed items below are filled in.

---

**Project:** Qwen4 Reasoning Lab - a paired-statistics study of verifiable-reward fine-tuning for Qwen4-35B-A3B
**Applicant:** independent developer (GitHub: cwRising, X: [your handle])
**Repository:** https://github.com/cwRising/qwen4-reasoning-lab
**Requested credit:** $1,000 (released in gated stages; see below)

## What I am doing
Qwen4-35B-A3B (Apache-2.0, ~56B parameters, MoE) is already post-trained for reasoning. I am testing, with proper
statistics, whether verifier-checked training signal improves it further: (1) LoRA SFT on rejection-sampled self-traces
that a rule-based verifier accepts, then (2) asynchronous GRPO with LoRA (TRL `AsyncGRPOTrainer`) using rule-based
correctness/format rewards. Benchmarks: GSM8K, MATH-500, ARC-Challenge, LogiQA, each on its official test set, compared
to the untouched base model with paired bootstrap confidence intervals and exact McNemar tests.

The honest prior is that gains may be small or null; a clear negative result with open code is an acceptable and
useful outcome. Targets are therefore defined as falsifiable statistical criteria, not promised percentages.

## Since the previous request
The earlier request was declined because the repository did not yet show a working baseline evaluation. It now
does: the untouched Qwen4-35B-A3B was evaluated on all four official test sets ([N] problems in total) through a
hosted API, with no credit used. Results, with 95% bootstrap CIs and every per-problem output, are in
`results/baseline-api/` ([link to RESULTS.md]):

| benchmark | accuracy | 95% CI | hit token limit |
|---|---|---|---|
| GSM8K | [x]% | [lo-hi] | [x]% |
| MATH-500 | [x]% | [lo-hi] | [x]% |
| ARC-Challenge | [x]% | [lo-hi] | [x]% |
| LogiQA | [x]% | [lo-hi] | [x]% |

[One or two sentences on what the baseline implies: which benchmarks have headroom and are training targets,
which are saturated and become regression guards, and how the measured completion lengths changed the budget.]

## What already exists (before any credit is used)
* A complete base-model baseline on the four official test sets (above), produced by the same evaluation code that
  will score the tuned models.
* Public repo with a CPU-tested core: answer extraction, symbolic verifiers, TRL reward functions, dataset hygiene
  (official-split separation, de-duplication, 13-gram test decontamination), evaluation statistics - covered by a CI test suite.
* End-to-end tests of the evaluation and rejection-sampling scripts against a fake OpenAI-compatible server.
* Launch scripts for vLLM serving, LoRA SFT and async GRPO, and a documented smoke-test gate. The GPU scripts have
  **not** been run yet - that is the first thing the credit would pay for. Stage 1 below re-runs the baseline under
  the local vLLM flags that will also serve the tuned adapters, so the base-vs-tuned comparison is like for like.

## Why GPU credit is needed
The BF16 policy is ~114 GB, so training needs H200-class memory: one H200 serves rollouts with vLLM while a second trains
the LoRA adapter (the topology of the official Hugging Face/TRL Qwen4 example). I have no local GPU.

## Staged use of credit (hard caps, stop on failure)
| Stage | Cap | Output |
|---|---|---|
| 0 Smoke test | $30 | environment, template, memory fit, measured throughput |
| 1 Baseline | $60 | base-model scores with CIs on 4 benchmarks |
| 2 RFT + SFT | $300 | adapter + eval |
| 3 GRPO | $350 | adapter + eval |
| 4 Final eval and report | $120 | paired comparison report |
| Reserve | $140 | reruns |

At the current top of the H200 price range ($5.76/GPU-h) the full plan would not fit $1,000, so GRPO scope shrinks first.
A smaller grant would still fund stages 0-2.

## Public deliverables
GitHub code and configs; Hugging Face LoRA adapters with model cards; per-sample evaluation outputs; the comparison
report including null/negative results; dataset sources and license notes.

## Acknowledgement of Lium
Lium will be credited in the repository README, in every Hugging Face model card released from this work, and in the
final report, with the sentence: "GPU compute for this work was provided by Lium (lium.io)."
