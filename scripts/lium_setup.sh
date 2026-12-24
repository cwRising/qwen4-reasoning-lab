#!/usr/bin/env bash
# One-time setup for training inside a rented GPU pod, from the repo root. Rent the pod with the image
# vllm/vllm-openai:qwen4: Qwen4 is not in the released vLLM (0.35.0). The baseline needs none of this: see gpu_baseline.sh.
# Secrets: export HF_TOKEN in the pod's shell (never commit it, never paste it into chat or logs).
set -euo pipefail
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python3 --version

pip install -U pip
# Not trl[vllm]: that would replace the image's vLLM with a release that cannot load Qwen4.
pip install "trl>=1.20" "transformers>=5.27" peft accelerate datasets xgrammar tiktoken
pip install -e ".[eval]"

if ! python3 -c "from vllm import ModelRegistry; assert 'Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs()"; then
  echo "!! this vLLM cannot load Qwen4: rent the pod with the image vllm/vllm-openai:qwen4" >&2
  exit 1
fi
python3 -c "import transformers, trl, peft; print('transformers', transformers.__version__, '| trl', trl.__version__, '| peft', peft.__version__)"

if [[ -n "${HF_TOKEN:-}" ]]; then
  python3 -c "from huggingface_hub import login; import os; login(os.environ['HF_TOKEN'])"
  echo "Hugging Face login OK"
else
  echo "HF_TOKEN not set: fine for downloading the public model; required only to push adapters."
fi
