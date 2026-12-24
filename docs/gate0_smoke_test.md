# Gate 0: checks before spending credit

## Done without a GPU

| Check | What it showed | Repeat it |
|:--|:--|:--|
| Chat template | The prompt already ends with `<think>`; with thinking off it holds an empty `<think></think>`. With Qwen's own tokenizer, TRL cannot tell the thinking from the answer, and a thought cut off mid-way with a guess in it would have **earned full reward**. `tokenizer-compat`, in the same model repository, fixes that | `python scripts/train_grpo.py --check-tokenizer` |
| Model structure | The 256 routed experts are fused 3-D tensors that LoRA does not wrap. `all-linear` would have adapted the vision tower and internal gates as well; the configs now name the text layers | `python scripts/inspect_model.py` |
| Training code | Real TRL steps on a tiny random Qwen4-MoE: every config key exists, the loss covers exactly the thinking and the answer, every LoRA tensor moves, in both modes | `python scripts/cpu_training_check.py` |
| GRPO loop | TRL's real async GRPO loop trained Qwen3-0.6B on two-digit additions, with CPU stand-ins for vLLM and FlashAttention: rollouts, rewards, adapter updates and checkpoints work, and the reward rises ([results](../results/cpu-grpo/README.md)) | `python scripts/cpu_grpo_check.py --out runs/cpu-grpo` |
| Data | 23,468 official training rows, 206 dropped for overlapping a test set, 9,000 + 1,000 kept ([counts](../results/data-audit/summary.json)) | `python scripts/prepare_data.py` |
| Evaluation | The real model, 2-bit build on a CPU: 36 problems in both modes, no failed request ([results](../results/cpu-smoke/RESULTS.md)) | [how](../results/cpu-smoke/README.md) |
| GPU scripts | `gpu_baseline.sh` and the Lium workflow run from start to finish against stand-ins for vLLM, `nvidia-smi` and `lium` | `pytest` |

`cpu_training_check.py` and `--check-tokenizer` need `pip install torch transformers trl peft datasets xgrammar tiktoken`.

## Left for one node with two H200s

About three hours, at most $30. Stop if it takes more.

1. **Environment.** `bash scripts/lium_setup.sh` on the image `vllm/vllm-openai:qwen4`. Passes when `nvidia-smi` shows two GPUs with
   141 GB and vLLM, TRL and PEFT import.
2. **GRPO.** In two shells:

   ```bash
   scripts/serve_vllm_grpo.sh
   ```

   ```bash
   python scripts/train_grpo.py --train-mode off --train-file data/processed/train.jsonl --max-steps 20
   ```

   Passes when the log says `Adapter-only vLLM sync enabled`, the trainer does not run out of memory and a reward is logged for
   every step. Write down the seconds per update and put them into `src/qwen4lab/budget.py`.
3. **SFT.** Sample a few problems (`scripts/sample_rft.py --limit 50`), then run `python scripts/train_sft.py`. Passes when it fits
   and the loss falls. Write down the seconds per row.

If memory does not fit, lower `token_budget`, then the LoRA rank, then split the trainer over a third GPU. If a step fails for
a reason not covered here, stop the pod and debug on the CPU.
