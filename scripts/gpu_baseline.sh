#!/usr/bin/env bash
# Gate 0 + Gate 1 on one GPU machine (a Lium pod, or any Linux box with an NVIDIA GPU), in one command:
# build the four official test sets, serve Qwen4-35B-A3B with vLLM, smoke-test it, run the baseline twice - thinking
# (reasoning_effort=high) into results/baseline-gpu/, direct (off) into results/baseline-gpu-nothink/ - and check
# both with the publish gate. The difference between the two is the room a cheaper mode has to improve
# (docs/research_plan.md). Each directory holds summary.json, samples_*.jsonl, environment.json and RESULTS.md.
#
#   bash scripts/gpu_baseline.sh              # all 3,642 problems
#   LIMIT=50 bash scripts/gpu_baseline.sh     # first 50 problems of each benchmark
#
# vLLM: the newest release (0.35.0) cannot load this model - its architecture, Qwen4MoeForConditionalGeneration, is
# only registered in later builds. Run this inside the official image vllm/vllm-openai:qwen4, as the workflow
# .github/workflows/gpu-baseline-lium.yml does; without a `vllm` on PATH the script installs the nightly build.
# Either way it checks that vLLM knows the architecture BEFORE downloading the weights.
#
# Checkpoint: BF16 (Qwen/Qwen4-35B-A3B, 113.6 GB) on GPUs with >= 130 GB (H200, B200), otherwise FP8
# (Qwen/Qwen4-35B-A3B-FP8, 60.2 GB), which Hugging Face's own recipe serves on one 80 GB H100. MODEL overrides it.
#
# Several GPUs: TP=2 serves one model on GPUs 0 and 1 (tensor parallel), e.g. two 48 GB L40S. PLATFORM (free text, such as
# "Modal, gpu=H200") is written into environment.json.
#
# Overrides: MODEL, LIMIT, OUT, OUT_NOTHINK, CONCURRENCY, MAX_TOKENS, MAX_MODEL_LEN, PORT, VENV, REASONING_PARSER, TP,
#   KV_FLAGS (unset: vLLM's default KV cache, then FP8 KV if the server fails to start), MIN_CUDA (nightly install
#   only), SKIP_INSTALL=1 (use the current Python environment), DATA_DIR, LOGS, HEALTH_TIMEOUT.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-results/baseline-gpu}"
OUT_NOTHINK="${OUT_NOTHINK:-$OUT-nothink}"
SMOKE_OUT="${SMOKE_OUT:-results/smoke-gpu}"
DATA_DIR="${DATA_DIR:-data/processed}"
LOGS="${LOGS:-logs}"
LIMIT="${LIMIT:-0}"
PORT="${PORT:-8000}"
CONCURRENCY="${CONCURRENCY:-64}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_TOKENS="${MAX_TOKENS:-16384}"
MIN_CUDA="${MIN_CUDA:-13.0}"
ARCH="${ARCH:-Qwen4MoeForConditionalGeneration}"
TP="${TP:-1}"                              # GPUs per server
VENV="${VENV:-$HOME/venv-qwen4lab}"          # evaluation client only; vLLM keeps its own environment
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-2700}"   # model download + load + CUDA graph capture
export HF_HOME="${HF_HOME:-$HOME/hf}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
mkdir -p "$LOGS" "$HF_HOME"

log() { printf '\n[%s] == %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { printf '\n[%s] !! %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; exit 1; }
version_ge() { [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" == "$2" ]]; }

# ---------------------------------------------------------------- hardware
log "GPU"
command -v nvidia-smi > /dev/null || die "nvidia-smi not found: this script needs an NVIDIA GPU"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv | tee "$LOGS/gpu.csv"
VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | tr -dc '0-9')
CUDA_DRIVER=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -n1)
echo "GPU 0: ${VRAM_MIB} MiB; the driver supports CUDA ${CUDA_DRIVER:-unknown}"
[[ "$TP" =~ ^[1-9][0-9]*$ ]] || die "TP must be a whole number of GPUs, got '$TP'"
if (( TP > 1 )); then                      # read by scripts/serve_vllm_eval.sh
  export GPU EXTRA_ARGS
  GPU=$(seq -s, 0 $((TP - 1)))
  EXTRA_ARGS="${EXTRA_ARGS:-} --tensor-parallel-size $TP"
  echo "serving on GPUs $GPU (tensor parallel $TP)"
fi

# ---------------------------------------------------------------- vLLM
# An SSH session does not inherit the image's environment; process 1 has it.
if ! command -v vllm > /dev/null; then
  image_path=$({ tr '\0' '\n' < /proc/1/environ; } 2> /dev/null | sed -n 's/^PATH=//p' | head -n1 || true)
  if [[ -n "$image_path" ]]; then export PATH="$PATH:$image_path"; fi
fi
if ! command -v vllm > /dev/null; then
  [[ "${SKIP_INSTALL:-0}" != 1 ]] || die "SKIP_INSTALL=1, but there is no vllm on PATH"
  [[ -z "$CUDA_DRIVER" ]] || version_ge "$CUDA_DRIVER" "$MIN_CUDA" \
    || die "the driver supports CUDA $CUDA_DRIVER, but vLLM's nightly build needs CUDA >= $MIN_CUDA: use a node with a newer driver"
  log "No vllm on PATH: installing the nightly build"
  python3 -m pip install -q uv || python3 -m pip install -q --break-system-packages uv
  python3 -m uv venv -q --seed --python 3.12 "$HOME/venv-vllm"
  python3 -m uv pip install -q --python "$HOME/venv-vllm/bin/python" -U vllm hf_transfer \
    --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
  export PATH="$HOME/venv-vllm/bin:$PATH"
fi
VLLM_PY=$(sed -n '1s/^#! *//p' "$(command -v vllm)")
case "$VLLM_PY" in */env\ *) VLLM_PY="${VLLM_PY#*/env }" ;; esac
log "vLLM: $(command -v vllm)"
"$VLLM_PY" - "$ARCH" << 'EOF' || die "this vLLM build cannot serve $ARCH. Use the image vllm/vllm-openai:qwen4"
import sys
import vllm
archs = vllm.ModelRegistry.get_supported_archs()
print(f"version {vllm.__version__}; knows {sys.argv[1]}: {sys.argv[1] in archs}")
sys.exit(sys.argv[1] not in archs)
EOF
export VLLM_PY
"$VLLM_PY" -c "import hf_transfer" 2> /dev/null || export HF_HUB_ENABLE_HF_TRANSFER=0

# ---------------------------------------------------------------- evaluation client
if [[ "${SKIP_INSTALL:-0}" != 1 ]]; then
  log "Evaluation client in $VENV"
  if [[ ! -x "$VENV/bin/python" ]]; then
    python3 -m venv "$VENV" \
      || { apt-get update -qq && apt-get install -y -qq python3-venv && python3 -m venv "$VENV"; }
  fi
  # shellcheck disable=SC1091
  . "$VENV/bin/activate"
  python3 -m pip install -q -U pip
  python3 -m pip install -q -e ".[eval]"
fi

# ---------------------------------------------------------------- data
log "Official test sets"
if [[ -f "$DATA_DIR/manifest_eval.json" ]] && compgen -G "$DATA_DIR/eval_*.jsonl" > /dev/null; then
  echo "using the test sets already in $DATA_DIR"
else
  python3 scripts/fetch_eval_sets.py --out "$DATA_DIR"
fi

# ---------------------------------------------------------------- model, parser
if [[ -z "${MODEL:-}" ]]; then
  if (( VRAM_MIB * TP >= 130000 )); then MODEL=Qwen/Qwen4-35B-A3B; else MODEL=Qwen/Qwen4-35B-A3B-FP8; fi
fi
if [[ -z "${REASONING_PARSER:-}" ]]; then
  # Qwen4's parser is Qwen3's (the same <think> tags) plus an off switch for thinking, which this evaluation never
  # uses (reasoning_effort=high), so qwen3 is a safe stand-in for a build without it.
  if "$VLLM_PY" -c "import importlib.util as u, sys; sys.exit(0 if u.find_spec('vllm.reasoning.qwen4_engine_reasoning_parser') else 1)" 2> /dev/null; then
    REASONING_PARSER=qwen4
  else
    REASONING_PARSER=qwen3
  fi
fi

# ---------------------------------------------------------------- serve
SERVER_PID=""
stop_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2> /dev/null; then
    kill -TERM -- "-$SERVER_PID" 2> /dev/null || kill -TERM "$SERVER_PID" 2> /dev/null || true
    for _ in $(seq 60); do kill -0 "$SERVER_PID" 2> /dev/null || break; sleep 1; done
    kill -KILL -- "-$SERVER_PID" 2> /dev/null || true
  fi
  SERVER_PID=""
}
trap stop_server EXIT

start_server() {  # $1: KV-cache flags
  MODEL="$MODEL" PORT="$PORT" MAX_MODEL_LEN="$MAX_MODEL_LEN" REASONING_PARSER="$REASONING_PARSER" KV_FLAGS="$1" \
    setsid bash scripts/serve_vllm_eval.sh > "$LOGS/vllm.log" 2>&1 < /dev/null &
  SERVER_PID=$!
}

wait_healthy() {
  local deadline=$((SECONDS + HEALTH_TIMEOUT))
  while (( SECONDS < deadline )); do
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/v1/models', timeout=5)" 2> /dev/null; then
      return 0
    fi
    kill -0 "$SERVER_PID" 2> /dev/null || return 1
    sleep 5
  done
  return 1
}

if [[ -n "${KV_FLAGS+set}" ]]; then KV_ATTEMPTS=("$KV_FLAGS"); else KV_ATTEMPTS=("" "--kv-cache-dtype fp8"); fi
KV_USED=""
SERVED=0
for kv in "${KV_ATTEMPTS[@]}"; do
  log "Serving $MODEL (reasoning parser $REASONING_PARSER, KV-cache flags: ${kv:-vLLM default})"
  start_server "$kv"
  if wait_healthy; then
    KV_USED="$kv"
    SERVED=1
    break
  fi
  echo "the server did not come up; last lines of its log:"
  tail -n 40 "$LOGS/vllm.log" || true
  stop_server
done
(( SERVED )) || die "vLLM did not start; see $LOGS/vllm.log"
SERVE_CMD=$(head -n1 "$LOGS/vllm.log")
echo "serving: $SERVE_CMD"

EVAL=(python3 scripts/evaluate.py --base-url "http://127.0.0.1:$PORT/v1" --model "$MODEL" --data-dir "$DATA_DIR"
      --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY")

# ---------------------------------------------------------------- smoke test
smoke() {  # $1: reasoning effort, $2: output directory
  "${EVAL[@]}" --reasoning-effort "$1" --limit 20 --save-reasoning --out "$2"
  python3 - "$1" "$2" << 'EOF'
import json, sys
from pathlib import Path
effort, out = sys.argv[1], Path(sys.argv[2])
sets = json.loads((out / "summary.json").read_text())["sets"]
for name, s in sets.items():
    recs = [json.loads(line) for line in (out / f"samples_{name}.jsonl").open()]
    thinking = sum(bool(r.get("reasoning")) or "<think>" in r["output"] for r in recs) / len(recs)
    print(f"  {name:14s} acc={s['accuracy']:.2f} format={s['format_rate']:.2f} errors={s['request_error_rate']:.2f} "
          f"thinking={thinking:.2f} tokens={s['mean_completion_tokens']:.0f}")
bad = sorted(k for k, s in sets.items() if s["request_error_rate"] > 0 or s["format_rate"] < 0.6)
if bad:
    sys.exit(f"smoke test (effort {effort}) failed on {bad} (request errors, or format rate below 0.6): stopping before the full run")
EOF
}
log "Smoke test, thinking: 20 problems per benchmark"
smoke high "$SMOKE_OUT"
log "Smoke test, direct: 20 problems per benchmark"
smoke off "$SMOKE_OUT-nothink"

# ---------------------------------------------------------------- baseline
no_errors() {  # $1: run directory
  python3 -c "import json, sys; s = json.load(open('$1/summary.json'))['sets']; sys.exit(0 if all(v['request_error_rate'] == 0 for v in s.values()) else 1)"
}
record() {  # $1: run directory, $2: evaluation seconds
MODEL="$MODEL" REASONING_PARSER="$REASONING_PARSER" KV_USED="$KV_USED" SERVE_CMD="$SERVE_CMD" \
EVAL_SECONDS="$2" CUDA_DRIVER="$CUDA_DRIVER" MAX_MODEL_LEN="$MAX_MODEL_LEN" TP="$TP" python3 - "$1" << 'EOF'
import json, os, subprocess, sys
from importlib import metadata
from pathlib import Path

out = Path(sys.argv[1])
def version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None
def server_version(pkg):  # vLLM lives in its own environment
    code = f"from importlib import metadata as m; print(m.version({pkg!r}))"
    r = subprocess.run([os.environ["VLLM_PY"], "-c", code], capture_output=True, text=True)
    return r.stdout.strip() or None
gpus = [dict(zip(("name", "memory_mib", "driver"), [c.strip() for c in line.split(",")]))
        for line in subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.splitlines()
        if line.strip()]
summary = json.loads((out / "summary.json").read_text())
tokens = sum(s["mean_completion_tokens"] * s["n_samples"] for s in summary["sets"].values())
secs = int(os.environ["EVAL_SECONDS"])
env = {
    "gpus": gpus, "gpu_count_visible": len(gpus), "gpu_used": f"CUDA_VISIBLE_DEVICES={os.environ.get('GPU', '0')}",
    "tensor_parallel": int(os.environ["TP"]), "platform": os.environ.get("PLATFORM") or None,
    "cuda_driver_version": os.environ.get("CUDA_DRIVER") or None,
    "model": os.environ["MODEL"], "reasoning_parser": os.environ["REASONING_PARSER"],
    "kv_cache_flags": os.environ["KV_USED"] or "vLLM default (model dtype)",
    "max_model_len": int(os.environ["MAX_MODEL_LEN"]), "serve_command": os.environ["SERVE_CMD"],
    "packages": {p: server_version(p) for p in ("vllm", "torch", "transformers")}
                | {p: version(p) for p in ("openai", "math-verify")},
    "eval_wall_seconds": secs, "completion_tokens_total": int(round(tokens)),
    "completion_tokens_per_second": round(tokens / secs, 1) if secs else None,
    "lium_pod": os.environ.get("LIUM_POD") or None,
}
(out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
print(json.dumps(env, indent=2))
EOF
}

run_mode() {  # $1: reasoning effort, $2: output directory, $3: name for the title
  local run=(--reasoning-effort "$1" --out "$2") gate=() t0=$SECONDS
  if (( LIMIT > 0 )); then run+=(--limit "$LIMIT"); gate+=(--allow-partial); fi
  "${EVAL[@]}" "${run[@]}"
  for attempt in 1 2 3; do
    no_errors "$2" && break
    log "Retrying the failed requests only (attempt $attempt)"
    "${EVAL[@]}" "${run[@]}" --resume
  done
  record "$2" "$((SECONDS - t0))"
  python3 scripts/results_table.py "$2" --title "Qwen4-35B-A3B base model on GPU, $3 (Gate 1)" --out "$2/RESULTS.md"
  no_errors "$2" || die "request errors remain after retries; results in $2 are not publishable yet"
  python3 scripts/verify_run.py "$2" --data-dir "$DATA_DIR" ${gate[@]+"${gate[@]}"} \
    || die "$2 does not recompute from its own logs; see the reasons above"
}
if (( LIMIT > 0 )); then what="first $LIMIT problems per benchmark"; else what="all problems"; fi
log "Baseline, thinking: $what"
run_mode high "$OUT" thinking
log "Baseline, direct: $what"
run_mode off "$OUT_NOTHINK" direct
python3 scripts/plot_figures.py budget "$OUT" --nothink "$OUT_NOTHINK" || echo "(figure skipped)"
log "What thinking buys (base = direct, tuned = thinking)"
python3 scripts/compare_results.py --base "$OUT_NOTHINK" --tuned "$OUT" --out "$OUT/THINKING_GAIN.md"
log "Done: $OUT/RESULTS.md, $OUT_NOTHINK/RESULTS.md"
