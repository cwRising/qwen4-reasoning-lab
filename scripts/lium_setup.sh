#!/usr/bin/env bash
# One-time setup inside a rented GPU pod (e.g. Lium). Run from the repo root.
# Secrets: export HF_TOKEN in the pod's shell (never commit it, never paste it into chat or logs).
set -euo pipefail
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python3 --version

pip install -U pip
pip install -U "trl[vllm,kernels,math_verify]>=1.14" peft accelerate datasets openai pyyaml numpy
pip install -e .

if ! python3 -c "import vllm" 2>/dev/null; then
  echo "!! vllm is not importable. Qwen4 needs a vLLM build with Qwen4 support;" >&2
  echo "   the official one is the Docker image vllm/vllm-openai:qwen4 - choose a pod template/image based on it." >&2
fi
python3 -c "import transformers, trl, peft; print('transformers', transformers.__version__, '| trl', trl.__version__, '| peft', peft.__version__)"

if [[ -n "${HF_TOKEN:-}" ]]; then
  python3 -c "from huggingface_hub import login; import os; login(os.environ['HF_TOKEN'])"
  echo "Hugging Face login OK"
else
  echo "HF_TOKEN not set: fine for downloading the public model; required only to push adapters."
fi
