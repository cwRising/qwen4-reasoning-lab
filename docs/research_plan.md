# Research plan

## Question

Qwen4-35B-A3B answers in two modes. With thinking on it is close to the ceiling of public maths benchmarks: the released
weights score 95.3% on AIME 2025 ([ISTA-DASLab's measurement](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
10 runs), so there is little left to gain on problems as easy as GSM8K's. In the direct mode, with thinking off, it writes its
steps into the answer instead; we found no published measurement of what that costs in accuracy on these four benchmarks.

**How much accuracy does thinking add, and can it be trained into the direct answers with rewards that a program can check?**

## Gate 1 decides what is trained

The baseline runs both modes over all 3,642 problems. The rule is fixed before it runs:

1. **Thinking is at least 3 points better**, pooled: the direct mode is trained to catch up. Recovering half of such a gap
   would still be visible to the pooled test (1.3 points at 8% flips, [statistics.md](statistics.md)).
2. **The gap is smaller, and accuracy with thinking is at most 95%:** the thinking mode is trained.
3. **Neither:** accuracy has no room left, so the target becomes length: the same right answers in fewer tokens. The direct
   mode is trained, and an answer counts only if it is right *and* no longer than the untouched model's median right answer to
   training problems of the same kind. About half of its right answers pass at the start, which leaves room by construction.
   Accuracy at any length is reported next to it. The code is `--shorten` in `scripts/sample_rft.py`, then `--caps` in
   `select_checkpoint.py` and `compare_results.py`.

The [first run on the real model](../results/cpu-smoke/README.md) got 35 of 36 problems right in both modes, with answers of
about the same length. That is far too little to apply the rule, but it makes case 3 a real possibility, so the plan has one.

## Arms

Both start from the untouched base model and adapt the same LoRA layers, so they differ only in the training signal.

| Arm | Signal | Data |
|---|---|---|
| **SFT** | the model's own answers that a rule-based verifier accepted. When the direct mode is trained, only the answer that followed the thinking is kept | problems the trained mode does not already solve every time |
| **GRPO** | 1 for a right final answer, 0 otherwise, compared within groups of 8 samples | problems the trained mode solves sometimes; equal rewards in a group teach nothing |

## Hypotheses

* **H1**: the SFT arm raises the pooled share of answers that count, in the trained mode (primary test in
  [statistics.md](statistics.md)).
* **H2**: the GRPO arm does.
* **H0**: no difference that these 3,642 problems can show. A plausible outcome, and it will be published like any other.

Also reported for both arms, without a hypothesis: tokens per answer, accuracy in the mode that was *not* trained, and all four
benchmarks separately. No "+N points" is promised.

Training curves (accuracy and answer length per step) are drawn by `scripts/plot_figures.py training` from the trainer's own log.
[This preview](../assets/demo_training_curves.svg) shows the layout with synthetic curves: invented data, no result.

## Gates

A failed gate stops the spending instead of using up the remaining credit ([compute_budget.md](compute_budget.md)).

| Gate | Purpose | Passes when |
|---|---|---|
| 0 | [checks on two GPUs](gate0_smoke_test.md) | 20 GRPO updates run, memory fits, only the adapter is synced, time per update is measured |
| 1 | baseline, both modes | all four test sets scored in both modes with no failed request, `verify_run.py` passes; the rule above picks the mode |
| 2 | sampling, then SFT | the chosen checkpoint scores at least as high as the base model on validation |
| 3 | GRPO | reward rises **and** the chosen checkpoint scores at least as high as the base model on validation |
| 4 | final comparison | three models, 8 samples per problem in the trained mode; report, adapters and all outputs published |

## Known risks

* **Memory.** The BF16 weights take 114 GB of the trainer's 141 GB. In order: lower `token_budget`, lower the LoRA rank, split
  the trainer over a third GPU.
* **Most weights stay frozen.** LoRA adapts attention, linear attention and the shared expert. It does not touch the 256 routed
  experts, which are stored as fused 3-D tensors, or the n-gram table (about 20B parameters).
* **Longer answers.** GRPO in the direct mode may simply teach the model to think in its answer. That is why accuracy is always
  shown against tokens.
* **Groups that teach nothing.** TRL drops a group when its 8 answers all earn the same, so each update needs more answers as the
  model gets better. The first runs of the loop on a CPU ended up waiting for minutes. So GRPO gets the problems the model solves
  only sometimes, and a run ends by itself once nearly every group is dropped.
* **Young software.** Qwen4 needs its own vLLM image, and the async GRPO trainer is new. Everything that can be checked without
  a GPU has been ([gate0_smoke_test.md](gate0_smoke_test.md)); the training loop has trained a small model on a CPU
  ([results](../results/cpu-grpo/README.md)), but has not run on a GPU yet.
* **Dataset licences.** LogiQA states none, so its problems are never redistributed ([data/README.md](../data/README.md)).

## Changed since the first version

| First plan | Now | Why |
|---|---|---|
| test split drawn from pooled training sources | official test sets, kept apart | comparable numbers, no leakage |
| SFT on the datasets' own solutions | the model's own verified answers | ARC and LogiQA have no solutions; GSM8K's are far terser than the model |
| train the thinking mode | the baseline picks the mode | thinking is probably too close to the ceiling |
| no plan for a model that is already too good | length becomes the target | both modes got 35 of the first 36 problems right |
| "at least one benchmark improves" | one pooled test per arm | four uncorrected tests find a false gain in about 10% of experiments |
| "no benchmark drops by more than 1 point" | losses tested like gains, intervals shown | no benchmark here is large enough to check it |
| "+3 to 5 points on GSM8K" | no promised gain | it was a guess |
