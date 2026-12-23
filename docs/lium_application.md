# Lium GPU grant: re-application

How Lium takes requests ([lium.io/grants](https://lium.io/grants)): email **support@lium.io from the address of your
Lium account**, say what you are building, link to it, and list the **GPU model and the hours** you need. There is no
fixed amount; credit expires within 90 days; requests that credit Lium publicly are prioritised. The first request was
declined because "the project repository does not yet show a working baseline evaluation with results".

## Before sending

- [ ] Run **Actions > GPU baseline on Lium** (see the README, *Reproduce*). It runs on a Lium GPU, which is itself
      evidence for this request, and commits `results/baseline-gpu/` plus the README table. A new account's $5
      signup credit covers part of it (one H100 for about 2-3 hours).
- [ ] The README's *Results* section shows the table (the workflow fills it in; check the numbers look sane).
- [ ] Re-derive [compute_budget.md](compute_budget.md) from the measured `completion_tokens_per_second` in
      `results/baseline-gpu/environment.json`, and update the hours below to match.
- [ ] Fill in every `[bracketed]` item below.

---

**To:** support@lium.io (from your Lium account's email address)
**Subject:** GPU grant request: Qwen4 Reasoning Lab (baseline now run on Lium, results in the repo)

Hi Lium team,

Thank you for reviewing my earlier request (Qwen4-35B-A3B reasoning study). You declined it because the repository did
not yet show a working baseline evaluation with results. It now does, and the baseline was run on a Lium GPU.

**What I am building.** An open, statistically careful study of verifiable-reward fine-tuning for Qwen4-35B-A3B
(Apache-2.0). Two arms, LoRA SFT on verifier-accepted self-generated reasoning traces and asynchronous GRPO with LoRA,
are compared with the untouched model on four official test sets using paired bootstrap confidence intervals and exact
McNemar tests. Null or negative results will be published too.
Repository: https://github.com/cwRising/qwen4-reasoning-lab

**Baseline (run on Lium).** The untouched model on all four official test sets, 3,642 problems, on one Lium
[H100] pod, through the repository's own pipeline (vLLM [version], [FP8] checkpoint), with every per-problem output
committed: https://github.com/cwRising/qwen4-reasoning-lab#results

| Benchmark | Accuracy | 95% CI | Hit token limit |
|---|---|---|---|
| GSM8K | [x]% | [lo - hi] | [x]% |
| MATH-500 | [x]% | [lo - hi] | [x]% |
| ARC-Challenge | [x]% | [lo - hi] | [x]% |
| LogiQA | [x]% | [lo - hi] | [x]% |

[One sentence on what this implies: which benchmarks have headroom and are training targets, which are saturated
and become regression guards.] Measured throughput was [N] completion tokens/s on one [H100], which the budget below
is based on.

**Also in place.** A grader audit over all 3,642 problems (44,986 of 44,986 completions with a known verdict graded
correctly; it found and fixed two grader bugs before any scoring), sha256-pinned test sets, 13-gram test-set
decontamination with a C++ accelerator, and a CI test suite.

**Request: GPU model and hours** (released in gated stages; a failed gate stops the spend):

| Stage | GPU | GPU-hours |
|---|---|---|
| Rejection sampling + evaluation of each arm | 1x H100 | [35] |
| LoRA SFT and async GRPO (one GPU serves rollouts with vLLM, one trains) | 2x H200 | [130] |
| Reserve for reruns | H100/H200 | [20] |
| **Total** | | **[185]** |

**Deliverables.** LoRA adapters with model cards on Hugging Face, per-problem outputs for every evaluation, a paired
comparison report, and all code and configs.

**Acknowledgement.** "GPU compute for this work was provided by Lium (lium.io)." in the README, in every model card and
in the final report, plus a post on X when the results are out.

Best regards,
[Your name]
[GitHub: cwRising · X: @your_handle]
