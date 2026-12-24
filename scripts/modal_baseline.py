#!/usr/bin/env python3
"""The GPU baseline (scripts/gpu_baseline.sh) on Modal's GPUs (modal.com), built so that a run goes on when the machine
that started it goes away: the app is deployed once, every GPU job is a call to it, and the results wait in the Modal
Volume `qwen4lab-results` until they are fetched.

    pip install modal==1.7.1                # and a token: `modal token set ...`, or MODAL_TOKEN_ID / MODAL_TOKEN_SECRET
    modal deploy scripts/modal_baseline.py
    python scripts/modal_baseline.py start                                # all 3,642 problems, both modes, one H200
    python scripts/modal_baseline.py start --gpus "H100!,H200,B200,A100-80GB,L40S:2" --limit 50
    python scripts/modal_baseline.py status <run>
    python scripts/modal_baseline.py fetch <run>                          # -> modal-out/<run>/<gpu>/results/..., logs/

`start --record run.json` writes the run and its calls to a file; `wait --record run.json` then waits until every GPU has
finished, and `cancel --record run.json` stops them (.github/workflows/gpu-baseline-modal.yml does all three).

GPU names are Modal's: "H100!" keeps an H100 (a plain "H100" may be upgraded to an H200), and "L40S:2" is two L40S that
serve one model together. gpu_baseline.sh picks the checkpoint: BF16 with at least 130 GB of GPU memory in total, FP8
below. Each GPU writes <run>/<gpu>/status.json (while it runs and when it ends) and results.tgz: the directories
gpu_baseline.sh writes (results/baseline-gpu, -nothink, the smoke tests) and its logs. Nothing is published from here;
the fetched runs are checked again with scripts/verify_run.py before they go into results/.

If the official image vllm/vllm-openai:qwen4 does not build on Modal, deploy with a plain CUDA 13 image instead, on
which gpu_baseline.sh installs vLLM's nightly build; `start` is the same:

    QWEN4LAB_IMAGE=nightly modal deploy scripts/modal_baseline.py
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

try:
    import modal
except ImportError:               # the helpers below are tested without Modal
    modal = None

ROOT = Path(__file__).resolve().parents[1]
APP_NAME, VOLUME_NAME = "qwen4lab-baseline", "qwen4lab-results"
REPO, RESULTS, WORK = "/root/qwen4-reasoning-lab", "/results", "/root/work"
IGNORE = ["data/raw", "data/processed", "outputs", "runs", "logs", "modal-out", "results/smoke*", "**/__pycache__",
          "**/*.egg-info", ".pytest_cache", ".venv", "**/*.so"]
VLLM_LOG_HEAD, VLLM_LOG_TAIL = 300, 3000      # lines of the server log kept in results.tgz


def slug(gpu: str) -> str:
    """'H100!' -> 'h100', 'L40S:2' -> 'l40s-x2', 'A100-80GB' -> 'a100-80gb'."""
    name, _, count = gpu.partition(":")
    return re.sub(r"[^a-z0-9-]", "", name.lower()) + (f"-x{count}" if count and count != "1" else "")


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return 1
    return max(1, sum(line.startswith("GPU ") for line in out.splitlines()))


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def trimmed(path: Path) -> str:
    lines = path.read_text(errors="replace").splitlines()
    if len(lines) <= VLLM_LOG_HEAD + VLLM_LOG_TAIL:
        return "\n".join(lines) + "\n"
    cut = len(lines) - VLLM_LOG_HEAD - VLLM_LOG_TAIL
    return "\n".join([*lines[:VLLM_LOG_HEAD], f"[... {cut} lines left out ...]", *lines[-VLLM_LOG_TAIL:]]) + "\n"


def headline(work: Path) -> dict:
    """Accuracy and tokens per benchmark of each finished run, for `status`."""
    out = {}
    for run in sorted((work / "results").glob("baseline-gpu*")):
        if (run / "summary.json").exists():
            sets = json.loads((run / "summary.json").read_text())["sets"]
            out[run.name] = {k: {"accuracy": round(v["accuracy"], 4), "problems": v.get("n_problems"),
                                 "mean_tokens": round(v["mean_completion_tokens"])} for k, v in sets.items()}
    return out


def run_in_container(repo: Path, out: Path, gpu: str, limit: int = 0, model: str = "", work: Path = Path(WORK),
                     base_env: dict | None = None, commit=lambda: None) -> dict:
    """Run gpu_baseline.sh in `repo`, then write results.tgz and status.json to `out` (a Volume directory on Modal)."""
    out.mkdir(parents=True, exist_ok=True)
    (work / "logs").mkdir(parents=True, exist_ok=True)
    started = time.time()
    status = {"gpu": gpu, "limit": limit, "state": "running", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(out / "status.json", status)
    commit()
    n = gpu_count()
    env = dict(base_env if base_env is not None else os.environ)
    env.update(LIMIT=str(limit), PLATFORM=f"Modal, gpu={gpu}", TP=str(n), OUT=str(work / "results/baseline-gpu"),
               OUT_NOTHINK=str(work / "results/baseline-gpu-nothink"), SMOKE_OUT=str(work / "results/smoke-gpu"),
               LOGS=str(work / "logs"))
    if model:
        env["MODEL"] = model
    subprocess.run(["git", "config", "core.fileMode", "false"], cwd=repo, capture_output=True)   # copies lose modes
    with (work / "logs/baseline.log").open("w") as log:
        proc = subprocess.Popen(["bash", "scripts/gpu_baseline.sh"], cwd=repo, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        code = proc.wait()
    vllm_log = work / "logs/vllm.log"
    if vllm_log.exists():
        vllm_log.write_text(trimmed(vllm_log))
    with tarfile.open(out / "results.tgz", "w:gz") as tar:
        for part in ("results", "logs"):
            if (work / part).exists():
                tar.add(work / part, arcname=part)
    status.update(state="done" if code == 0 else "failed", exit_code=code, gpus=n,
                  minutes=round((time.time() - started) / 60, 1), runs=headline(work))
    write_json(out / "status.json", status)
    commit()
    return status


if modal is not None:
    app = modal.App(APP_NAME)
    results_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    if os.environ.get("QWEN4LAB_IMAGE") == "nightly":       # baked into the image, so the container defines the same
        image = (
            modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
            .entrypoint([])
            .run_commands("apt-get update -qq && apt-get install -y -qq git curl python3 python3-venv python3-pip")
            .env({"QWEN4LAB_IMAGE": "nightly"})
        )
    else:
        image = (
            modal.Image.from_registry("vllm/vllm-openai:qwen4", setup_dockerfile_commands=[
                'RUN command -v python > /dev/null || ln -s "$(command -v python3)" /usr/local/bin/python'])
            .entrypoint([])
            .run_commands("command -v git > /dev/null || (apt-get update -qq && apt-get install -y -qq git)")
        )
    image = image.add_local_dir(ROOT, REPO, copy=True, ignore=IGNORE)

    @app.function(image=image, gpu="H200", timeout=5 * 3600, volumes={RESULTS: results_volume}, ephemeral_disk=300 * 1024)
    def baseline(run: str, gpu: str, limit: int = 0, model: str = "") -> dict:
        return run_in_container(Path(REPO), Path(RESULTS) / run / slug(gpu), gpu, limit, model, commit=results_volume.commit)


def start(a) -> None:
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    run = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + (f"-limit{a.limit}" if a.limit else "-full")
    hours = a.hours or (5.0 if a.limit == 0 else 2.0)
    fn = modal.Function.from_name(APP_NAME, "baseline")
    calls = {}
    for gpu in gpus:
        call = fn.with_options(gpu=gpu, timeout=int(hours * 3600)).spawn(run, gpu, a.limit, a.model)
        calls[gpu] = call.object_id
        print(f"{gpu:12s} started: call {call.object_id}, at most {hours:g} h")
    if a.record:
        write_json(Path(a.record), {"run": run, "calls": calls, "hours": hours, "limit": a.limit})
    print(f"\nrun {run}\n  progress:  python scripts/modal_baseline.py status {run}"
          f"\n  live log:  modal app logs {APP_NAME}\n  results:   python scripts/modal_baseline.py fetch {run}")


def read(volume, path: str) -> bytes:
    return b"".join(volume.read_file(path))


def status(a) -> None:
    volume = modal.Volume.from_name(VOLUME_NAME)
    for entry in volume.listdir(a.run):
        try:
            s = json.loads(read(volume, f"{entry.path}/status.json"))
        except Exception as e:                    # noqa: BLE001 - not written yet
            print(f"{entry.path}: no status yet ({type(e).__name__})")
            continue
        print(f"{s['gpu']:12s} {s['state']:8s} exit={s.get('exit_code', '-')} minutes={s.get('minutes', '-')}")
        for run, sets in (s.get("runs") or {}).items():
            print("   ", run, ", ".join(f"{k} {v['accuracy']:.1%} ({v['mean_tokens']} tokens)" for k, v in sets.items()))


def call_state(call_id: str) -> str:
    """'running', 'finished', or 'failed: <reason>' for a spawned call."""
    from modal.exception import FunctionTimeoutError, OutputExpiredError
    from modal.exception import TimeoutError as NotReady
    try:
        modal.FunctionCall.from_id(call_id).get(timeout=0)
        return "finished"
    except FunctionTimeoutError:                  # a subclass of NotReady: check it first
        return "failed: time limit"
    except OutputExpiredError:
        return "finished"
    except NotReady:
        return "running"
    except Exception as e:                        # noqa: BLE001 - the call raised, or its container died
        return f"failed: {type(e).__name__}: {str(e)[:200]}"


def wait(a) -> None:
    record = json.loads(Path(a.record).read_text())
    deadline = time.time() + record["hours"] * 3600 + 3600        # an hour for queueing and teardown
    while True:
        states = {gpu: call_state(call) for gpu, call in record["calls"].items()}
        print(time.strftime("%H:%M:%S"), ", ".join(f"{g}: {s}" for g, s in states.items()), flush=True)
        if all(s != "running" for s in states.values()):
            sys.exit(0 if all(s == "finished" for s in states.values()) else 1)
        if time.time() > deadline:
            sys.exit("still running after the time limit")
        time.sleep(a.every)


def cancel(a) -> None:
    record = json.loads(Path(a.record).read_text())
    for gpu, call in record["calls"].items():
        modal.FunctionCall.from_id(call).cancel(terminate_containers=True)
        print(f"{gpu}: cancelled {call}")


def fetch(a) -> None:
    volume, out = modal.Volume.from_name(VOLUME_NAME), Path(a.out)
    for entry in volume.listdir(a.run, recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE:
            continue
        dest = out / entry.path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(read(volume, entry.path))
        if dest.name == "results.tgz":
            with tarfile.open(dest) as tar:
                tar.extractall(dest.parent, filter="data")
        print("got", dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="start one job per GPU and return")
    s.add_argument("--gpus", default="H200", help='comma-separated Modal GPU names, e.g. "H100!,H200,L40S:2"')
    s.add_argument("--limit", type=int, default=0, help="problems per benchmark; 0 = all 3,642")
    s.add_argument("--model", default="", help="checkpoint; default: BF16 with >= 130 GB of GPU memory, else FP8")
    s.add_argument("--hours", type=float, default=0, help="time limit per GPU (default 5 for a full run, 2 with --limit)")
    s.add_argument("--record", default="", help="write the run and its calls to this JSON file")
    w = sub.add_parser("wait", help="wait until every GPU of a recorded run has finished")
    w.add_argument("--record", required=True)
    w.add_argument("--every", type=int, default=300, help="seconds between checks")
    w.set_defaults(fn=wait)
    c = sub.add_parser("cancel", help="stop every GPU of a recorded run")
    c.add_argument("--record", required=True)
    c.set_defaults(fn=cancel)
    for name, f in (("status", status), ("fetch", fetch)):
        p = sub.add_parser(name)
        p.add_argument("run")
        if name == "fetch":
            p.add_argument("--out", default="modal-out")
        p.set_defaults(fn=f)
    s.set_defaults(fn=start)
    a = ap.parse_args()
    if modal is None:
        sys.exit("pip install modal==1.7.1")
    a.fn(a)


if __name__ == "__main__":
    main()
