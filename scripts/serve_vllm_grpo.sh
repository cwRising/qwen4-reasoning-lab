#!/usr/bin/env bash
# vLLM rollout server for Async GRPO + LoRA on GPU 0. The trainer (scripts/train_grpo.py) runs on GPU 1.
# Flags follow the TRL/HF write-up "Async GRPO with LoRA": runtime LoRA loading + versioned adapters.
# --max-loras must be max_staleness + 2 (configs/grpo.yaml: max_staleness=4 -> 6), otherwise vLLM
# silently evicts a policy version that still has rollouts in flight.
# Deliberately NOT using nvfp4 KV cache here: rollouts must match the trainer's numerics as closely as possible.
# --weight-transfer-config is TRL's fallback when adapter sync is unavailable; --sleep-preserve-parameter-names then
# keeps the 41 GB n-gram table out of every sync (TRL docs: 22.6 s -> 1.75 s per sync on this model).
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen4-35B-A3B}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
LORA_RANK="${LORA_RANK:-16}"
MAX_STALENESS="${MAX_STALENESS:-4}"

export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1   # enables /v1/load_lora_adapter
export VLLM_SERVER_DEV_MODE=1               # enables /pause, /resume, /server_info (TRL needs all three)
export VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1     # keeps the pause before each weight sync short (TRL docs)
CUDA_VISIBLE_DEVICES="${GPU:-0}" exec vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" --trust-remote-code \
  --max-model-len "$MAX_MODEL_LEN" --logprobs-mode processed_logprobs --generation-config vllm \
  --weight-transfer-config '{"backend": "nccl"}' --sleep-preserve-parameter-names '*.ple_embedding.*' \
  --enable-lora --max-lora-rank "$LORA_RANK" --max-loras "$((MAX_STALENESS + 2))"
