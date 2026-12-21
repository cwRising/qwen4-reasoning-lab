# Research plan

## Question
Can verifier-checked training signal (RFT-style SFT, then GRPO with rule-based rewards) measurably improve
`Qwen/Qwen4-35B-A3B` on public math / logic benchmarks - beyond sampling noise and without hurting the rest?

## Hypotheses (falsifiable)
* **H1** LoRA SFT on verified self-samples improves at least one benchmark (paired 95% CI excludes 0) with no
  benchmark regressing by more than 1 point and no large increase in mean completion tokens.
* **H2** Async GRPO, trained from the base model as an *independent arm* (the current `train_grpo.py` does not load the SFT
  adapter), improves over base under the same criteria. Stacking SFT -> GRPO is future work (see README roadmap).
* **H0 (null)** neither effect is distinguishable from noise. This is a plausible outcome: the model is already
  RL-post-trained, and in the official Hugging Face Qwen4 + TRL example an *earlier* adapter checkpoint
  beat a *later* one even as training reward kept rising. We therefore select checkpoints on a held-out
  validation set and report H0 results as results.

Gains are **not** promised in advance. If the Gate-1 baseline shows a benchmark is already saturated
(e.g. GSM8K >= 97%), it is dropped as a target and kept only as a regression guard.

## Stages and gates
| Gate | Purpose | Pass criterion |
|---|---|---|
| 0 | Smoke test ([details](gate0_smoke_test.md)) | model loads, template/tags confirmed, LoRA targets chosen, 20-step GRPO runs with `Adapter-only vLLM sync enabled`, memory fits, step time measured |
| 1 | Baseline | base model scored on all four test sets with CIs; format rate and truncation rate known |
| 2 | RFT sampling + SFT | validation accuracy >= base; best checkpoint chosen on val only |
| 3 | GRPO | reward rises *and* val accuracy does not fall; checkpoint chosen on val only |
| 4 | Final evaluation | paired comparison tables (`compare_results.py`), failure analysis, report |

Spending is capped per gate ([compute_budget.md](compute_budget.md)); a failed gate stops the run instead of
consuming the remaining credit.

## Deviations from the initial plan, and why
* **Split:** the initial plan pooled sources into 8k/1k/1k. Replaced by train/val from official train splits +
  separate official test sets (comparability, no leakage). Same 10,000-example training budget.
* **SFT data:** dataset solutions -> verified self-samples (ARC/LogiQA have no rationale; see README).
* **AIME:** dropped from training (tiny, high contamination risk). May be added later as an *evaluation-only* set.
* **Targets:** fixed "+3-5 points on GSM8K" removed in favour of the paired-CI criteria above.

## Known risks
* **Memory:** BF16 weights are ~114 GB (56.8B parameters incl. 20.5B PLE) on a 141 GB GPU for the trainer.
  Mitigations in order: lower `token_budget`, keep gradient checkpointing, lower LoRA rank, then a third GPU / FSDP.
* **Unverified assumptions:** reasoning tags, LoRA target modules (if the 256 routed experts are stored as fused 3-D tensors - likely but
  unverified - LoRA `all-linear` will skip them, so only attention/shared/dense layers would be adapted), chat-template handling of reasoning in assistant turns.
* **Stack churn:** Qwen4 needs a vLLM build with Qwen4 support; TRL `AsyncGRPOTrainer` options may differ by version
  (`train_grpo.py` prints every config key the installed version ignores).
* **Pod availability:** at the time of writing Lium listed only ~13 H200 GPUs across 6 pods; a 2-GPU single-pod slot must actually be available.
* **Dataset licensing:** confirm every dataset card before release ([data/README.md](../data/README.md)).
