# Lium GPU grant: second request

Lium takes requests by email ([lium.io/grants](https://lium.io/grants)): write to **support@lium.io from the address of your Lium
account**, say what you are building, link to it, and name the **GPU model and the hours**. Credit expires after 90 days, and
requests that credit Lium publicly are preferred. The first request was declined because "the project repository does not yet show
a working baseline evaluation with results".

## Before sending

- [ ] Run **Actions → GPU baseline on Lium** (README, *Reproduce*). It runs on a Lium GPU and commits both runs and the table on the
      homepage. The $5 signup credit covers part of it.
- [ ] Look at the homepage: the *Results* section now shows the baseline.
- [ ] Put the measured tokens per answer and speed into [`budget.py`](../src/qwen4lab/budget.py), run
      `python -m qwen4lab.budget`, and copy the new hours to [compute_budget.md](compute_budget.md), the README and the table below.
- [ ] Apply the rule of [research_plan.md](research_plan.md), *Gate 1*, and keep the matching target below.
- [ ] Fill in every `[bracket]`.

---

**To:** support@lium.io
**Subject:** GPU grant request: Qwen4 Reasoning Lab (baseline now in the repository, run on Lium)

Hi Lium team,

You declined my first request because the repository did not yet show a working baseline evaluation with results. It does now, and
the baseline ran on a Lium GPU: https://github.com/cwRising/qwen4-reasoning-lab#results

**The question.** Qwen4-35B-A3B can think before it answers, or answer directly. How much accuracy does thinking add, and can it be
trained into the direct answers with rewards that a program can check? I compare two LoRA adapters, SFT on the model's own verified
answers and async GRPO, with the untouched model.

**Baseline.** All 3,642 problems of four official test sets, both modes, one [H100]. Every answer is in the repository, and every
number is recomputed from them before it is published.

| Benchmark | Thinking | Tokens | Direct | Tokens |
|---|---|---|---|---|
| GSM8K | [x]% | [n] | [x]% | [n] |
| MATH-500 | [x]% | [n] | [x]% | [n] |
| ARC-Challenge | [x]% | [n] | [x]% | [n] |
| LogiQA | [x]% | [n] | [x]% | [n] |

Thinking is worth [x] points over all problems (95% CI [lo] to [hi]). By the rule I fixed before the run, the training target is
[more right answers in the direct mode / more right answers when thinking / the same right answers in fewer tokens].

**What was checked before asking for compute.** The graders judge all 44,986 answers with a known verdict correctly. 206 training
rows that overlapped a test set were removed. The training code has run real TRL steps on a small random Qwen4 on a CPU. The four
test sets together can show a gain of about 1.3 points.

**Request: 120 H200 GPU-hours.** A stage that fails its check ends the spending, and unused credit stays unused.

| Stage | GPUs | GPU-hours |
|---|---|---|
| Sampling, SFT and its validation | 1x H200 | 31 |
| Async GRPO: one GPU generates, one trains | 2x H200 | 43 |
| Final comparison: three models, 8 answers per problem | 1x H200 | 22 |
| Reserve, 25% | | 24 |

The derivation is in the repository: https://github.com/cwRising/qwen4-reasoning-lab/blob/main/docs/compute_budget.md

**What you get.** Adapters with model cards on Hugging Face, every answer of every run, and a report that is published whatever it
shows. "GPU compute for this work was provided by Lium (lium.io)" goes into the README, every model card and the report, plus a post
on X when the results are out.

Best regards,
[your name]
[GitHub: cwRising, X: @your_handle]
