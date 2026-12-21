#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (optionally with LoRA adapters) for evaluation / rejection sampling.
# Flags follow the official recipe in the Hugging Face "Welcome Qwen 4" post (single H200, BF16).
# IMPORTANT: use IDENTICAL flags when serving the base model and tuned adapters, otherwise the
# comparison is confounded. Needs a vLLM build with Qwen4 support (official image: vllm/vllm-openai:qwen4).
#
#   scripts/serve_vllm_eval.sh                                         # base model
#   LORA_MODULES="sft=outputs/sft/final_adapter grpo=outputs/grpo/final_adapter" scripts/serve_vllm_eval.sh
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen4-35B-A3B}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
LORA_RANK="${LORA_RANK:-32}"
GPU="${GPU:-0}"

args=(serve "$MODEL" --host 0.0.0.0 --port "$PORT" --trust-remote-code
      --max-model-len "$MAX_MODEL_LEN"
      --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8
      --reasoning-parser qwen4)

if [[ "${SPEC:-0}" == "1" ]]; then   # MTP speculative decoding: faster, same output distribution
  args+=(--speculative-config '{"method": "mtp", "num_speculative_tokens": 2, "index_share_for_mtp_iteration": true}')
fi
if [[ -n "${LORA_MODULES:-}" ]]; then
  args+=(--enable-lora --max-lora-rank "$LORA_RANK" --lora-modules)
  for m in $LORA_MODULES; do args+=("$m"); done
fi
echo "CUDA_VISIBLE_DEVICES=$GPU vllm ${args[*]}"
CUDA_VISIBLE_DEVICES="$GPU" exec vllm "${args[@]}"
