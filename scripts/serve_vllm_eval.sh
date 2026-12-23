#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (optionally with LoRA adapters) for evaluation / rejection sampling.
# Defaults follow the official single-H200 BF16 recipe in the Hugging Face "Welcome Qwen 4" post.
# IMPORTANT: use IDENTICAL settings when serving the base model and tuned adapters, otherwise the
# comparison is confounded. scripts/gpu_baseline.sh records the exact command in environment.json.
#
#   scripts/serve_vllm_eval.sh                                         # base model
#   LORA_MODULES="sft=outputs/sft/final_adapter grpo=outputs/grpo/final_adapter" scripts/serve_vllm_eval.sh
#   MODEL=Qwen/Qwen4-35B-A3B-FP8 KV_FLAGS="" scripts/serve_vllm_eval.sh   # one 80 GB GPU, default KV cache
#
# Environment overrides:
#   MODEL, PORT, MAX_MODEL_LEN, GPU, LORA_RANK, SPEC=1 (MTP speculative decoding)
#   REASONING_PARSER  qwen4 (vLLM builds after 0.35.0) or qwen3 (0.35.0: same <think> tags, thinking on)
#   KV_FLAGS          KV-cache flags; default is the recipe's NVFP4 KV cache. KV_FLAGS="" = vLLM's default
#   SERVED_NAME       --served-model-name (default: the model id)
#   EXTRA_ARGS        anything else, appended verbatim
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen4-35B-A3B}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
LORA_RANK="${LORA_RANK:-32}"
GPU="${GPU:-0}"
REASONING_PARSER="${REASONING_PARSER:-qwen4}"
KV_FLAGS="${KV_FLAGS---kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8}"
SERVED_NAME="${SERVED_NAME:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

args=(serve "$MODEL" --host 0.0.0.0 --port "$PORT" --trust-remote-code
      --max-model-len "$MAX_MODEL_LEN" --reasoning-parser "$REASONING_PARSER")
read -r -a kv <<< "$KV_FLAGS"
args+=(${kv[@]+"${kv[@]}"})
if [[ -n "$SERVED_NAME" ]]; then
  args+=(--served-model-name "$SERVED_NAME")
fi
if [[ "${SPEC:-0}" == "1" ]]; then   # MTP speculative decoding: faster, same output distribution
  args+=(--speculative-config '{"method": "mtp", "num_speculative_tokens": 2, "index_share_for_mtp_iteration": true}')
fi
if [[ -n "${LORA_MODULES:-}" ]]; then
  args+=(--enable-lora --max-lora-rank "$LORA_RANK" --lora-modules)
  read -r -a lora <<< "$LORA_MODULES"
  args+=("${lora[@]}")
fi
read -r -a extra <<< "$EXTRA_ARGS"
args+=(${extra[@]+"${extra[@]}"})
echo "CUDA_VISIBLE_DEVICES=$GPU vllm ${args[*]}"
CUDA_VISIBLE_DEVICES="$GPU" exec vllm "${args[@]}"
