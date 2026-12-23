#!/usr/bin/env bash
# Gate 0 + Gate 1 on one GPU machine (a Lium pod, or any Linux box with an NVIDIA GPU), in one command:
# install vLLM, build the four official test sets, serve Qwen4-35B-A3B, smoke-test it, run the baseline
# and write results/baseline-gpu/ (summary.json, samples_*.jsonl, environment.json, RESULTS.md).
#
#   bash scripts/gpu_baseline.sh              # all 3,642 problems
#   LIMIT=50 bash scripts/gpu_baseline.sh     # first 50 problems of each benchmark
#
# The checkpoint follows GPU memory: BF16 (Qwen/Qwen4-35B-A3B, ~114 GB) on GPUs with >= 130 GB (H200, B200),
# otherwise FP8 (Qwen/Qwen4-35B-A3B-FP8, ~57 GB), which fits one 80 GB H100. Set MODEL to override.
# Needs an NVIDIA driver for CUDA >= 13.0: vLLM >= 0.35 installs torch 2.14, built for CUDA 13.
# The GitHub workflow .github/workflows/gpu-baseline-lium.yml runs this on a rented Lium GPU.
#
# Overrides: MODEL, LIMIT, OUT, CONCURRENCY, MAX_TOKENS, MAX_MODEL_LEN, PORT, VLLM_SPEC, VENV,
#   REASONING_PARSER, KV_FLAGS (unset: vLLM's default KV cache, then FP8 KV if the server fails to start),
#   SKIP_INSTALL=1 (use the current Python environment), ALLOW_OLD_DRIVER=1, DATA_DIR, LOGS, HEALTH_TIMEOUT.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-results/baseline-gpu}"
SMOKE_OUT="${SMOKE_OUT:-results/smoke-gpu}"
DATA_DIR="${DATA_DIR:-data/processed}"
LOGS="${LOGS:-logs}"
LIMIT="${LIMIT:-0}"
PORT="${PORT:-8000}"
CONCURRENCY="${CONCURRENCY:-64}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_TOKENS="${MAX_TOKENS:-16384}"
VLLM_SPEC="${VLLM_SPEC:-vllm>=0.35.0}"
VENV="${VENV:-$HOME/venv-qwen4lab}"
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
if [[ "${SKIP_INSTALL:-0}" != 1 && "${ALLOW_OLD_DRIVER:-0}" != 1 && -n "$CUDA_DRIVER" ]] \
    && ! version_ge "$CUDA_DRIVER" 13.0; then
  die "the driver supports CUDA $CUDA_DRIVER, but $VLLM_SPEC needs CUDA >= 13.0: use a node with a newer driver"
fi

# ---------------------------------------------------------------- software
if [[ "${SKIP_INSTALL:-0}" != 1 ]]; then
  log "Python environment $VENV with $VLLM_SPEC"
  if [[ ! -x "$VENV/bin/python" ]]; then
    python3 -m venv "$VENV" \
      || { apt-get update -qq && apt-get install -y -qq python3-venv && python3 -m venv "$VENV"; }
  fi
  # shellcheck disable=SC1091
  . "$VENV/bin/activate"
  python3 -m pip install -q -U pip
  python3 -m pip install -q "$VLLM_SPEC" hf_transfer matplotlib
  python3 -m pip install -q -e ".[test]"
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
  if (( VRAM_MIB >= 130000 )); then MODEL=Qwen/Qwen4-35B-A3B; else MODEL=Qwen/Qwen4-35B-A3B-FP8; fi
fi
if [[ -z "${REASONING_PARSER:-}" ]]; then
  # vLLM 0.35.0 can load Qwen4 but has no `qwen4` parser yet. Qwen4's parser is Qwen3's (the same <think> tags)
  # plus an off switch for thinking, which this evaluation never uses (reasoning_effort=high).
  if python3 -c "import importlib.util as u, sys; sys.exit(0 if u.find_spec('vllm.reasoning.qwen4_engine_reasoning_parser') else 1)" 2> /dev/null; then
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
log "Smoke test: 20 problems per benchmark"
"${EVAL[@]}" --limit 20 --save-reasoning --out "$SMOKE_OUT"
python3 - "$SMOKE_OUT" << 'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
sets = json.loads((out / "summary.json").read_text())["sets"]
for name, s in sets.items():
    recs = [json.loads(line) for line in (out / f"samples_{name}.jsonl").open()]
    thinking = sum(bool(r.get("reasoning")) or "<think>" in r["output"] for r in recs) / len(recs)
    print(f"  {name:14s} acc={s['accuracy']:.2f} format={s['format_rate']:.2f} errors={s['request_error_rate']:.2f} "
          f"thinking={thinking:.2f} tokens={s['mean_completion_tokens']:.0f}")
bad = sorted(k for k, s in sets.items() if s["request_error_rate"] > 0 or s["format_rate"] < 0.6)
if bad:
    sys.exit(f"smoke test failed on {bad} (request errors, or format rate below 0.6): stopping before the full run")
EOF

# ---------------------------------------------------------------- baseline
if (( LIMIT > 0 )); then log "Baseline: first $LIMIT problems per benchmark"; else log "Baseline: all problems"; fi
RUN=(--out "$OUT")
if (( LIMIT > 0 )); then RUN+=(--limit "$LIMIT"); fi
no_errors() {
  python3 -c "import json, sys; s = json.load(open('$OUT/summary.json'))['sets']; sys.exit(0 if all(v['request_error_rate'] == 0 for v in s.values()) else 1)"
}
t0=$SECONDS
"${EVAL[@]}" "${RUN[@]}"
for attempt in 1 2 3; do
  no_errors && break
  log "Retrying the failed requests only (attempt $attempt)"
  "${EVAL[@]}" "${RUN[@]}" --resume
done
EVAL_SECONDS=$((SECONDS - t0))

# ---------------------------------------------------------------- record
log "Recording the environment"
MODEL="$MODEL" REASONING_PARSER="$REASONING_PARSER" KV_USED="$KV_USED" SERVE_CMD="$SERVE_CMD" VLLM_SPEC="$VLLM_SPEC" \
EVAL_SECONDS="$EVAL_SECONDS" CUDA_DRIVER="$CUDA_DRIVER" MAX_MODEL_LEN="$MAX_MODEL_LEN" python3 - "$OUT" << 'EOF'
import json, os, subprocess, sys
from importlib import metadata
from pathlib import Path

out = Path(sys.argv[1])
def version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None
gpus = [dict(zip(("name", "memory_mib", "driver"), [c.strip() for c in line.split(",")]))
        for line in subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.splitlines()
        if line.strip()]
summary = json.loads((out / "summary.json").read_text())
tokens = sum(s["mean_completion_tokens"] * s["n_samples"] for s in summary["sets"].values())
secs = int(os.environ["EVAL_SECONDS"])
env = {
    "gpus": gpus, "gpu_count_visible": len(gpus), "gpu_used": "GPU 0 (CUDA_VISIBLE_DEVICES=0)",
    "cuda_driver_version": os.environ.get("CUDA_DRIVER") or None,
    "model": os.environ["MODEL"], "reasoning_parser": os.environ["REASONING_PARSER"],
    "kv_cache_flags": os.environ["KV_USED"] or "vLLM default (model dtype)",
    "max_model_len": int(os.environ["MAX_MODEL_LEN"]), "serve_command": os.environ["SERVE_CMD"],
    "vllm_spec": os.environ["VLLM_SPEC"],
    "packages": {p: version(p) for p in ("vllm", "torch", "transformers", "openai", "math-verify")},
    "eval_wall_seconds": secs, "completion_tokens_total": int(round(tokens)),
    "completion_tokens_per_second": round(tokens / secs, 1) if secs else None,
    "lium_pod": os.environ.get("LIUM_POD") or None,
}
(out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
print(json.dumps(env, indent=2))
EOF
python3 scripts/results_table.py "$OUT" --title "Qwen4-35B-A3B base model on GPU (Gate 1)" --out "$OUT/RESULTS.md"
python3 scripts/plot_figures.py budget "$OUT" || echo "(thinking-budget figure skipped)"
no_errors || die "request errors remain after retries; results in $OUT are not publishable yet"
log "Done: $OUT/RESULTS.md"
