"""The paid path, rehearsed for free: run every step of .github/workflows/gpu-baseline-lium.yml as GitHub would, with a
stand-in `lium` (and no network), and check what gets rented, removed and published."""
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
pytest.importorskip("matplotlib")
if not all(shutil.which(t) for t in ("jq", "git", "tar")):
    pytest.skip("needs jq, git and tar", allow_module_level=True)

FAKE_LIUM = r'''#!PYTHON
import json, os, shutil, subprocess, sys
from pathlib import Path
S = Path(os.environ["FAKE_STATE"]); cmd, a = sys.argv[1], sys.argv[2:]
with (S / "calls.log").open("a") as f: f.write(json.dumps(sys.argv[1:]) + "\n")
opt = lambda name: a[a.index(name) + 1]
out = lambda text: print(json.dumps({"ok": True, "results": [{"stdout": text, "stderr": "", "exit_code": 0}]}))
if cmd == "balance": print('{"balance": 5.0}')
elif cmd == "ls":
    node = lambda huid, gpu_h, **k: {"huid": huid, "price_per_gpu_hour": gpu_h, "price_per_hour": 8 * gpu_h, "gpu_count": 8,
                                     "available_gpu_count": 1, "min_gpu_count_ssh_only": 1, "disk_gb": 900} | k
    nodes = [node("full-node", 1.5, available_gpu_count=0), node("small-disk", 1.6, disk_gb=80),
             node("whole-host", 1.7, min_gpu_count_ssh_only=8), node("bad-start", 1.9), node("good-node", 2.1)]
    print(json.dumps([] if os.environ.get("FAKE_SOLD_OUT") else nodes))
elif cmd == "up":
    if a[0] == "bad-start": sys.exit('{"ok": false, "error": {"code": "pod_not_ready"}}')
    (S / "pod").write_text(opt("--name")); print(json.dumps({"pod": {"huid": "brave-fox-12"}}))
elif cmd == "exec":
    script = a[-1]
    if "nvidia-smi" in script: out("GPU 0: NVIDIA H100 80GB HBM3")
    elif "echo started" in script:
        if os.environ.get("FAKE_START_FAILS"): sys.exit("ssh failed")
        out("started")
    elif "echo RUNNING" in script:
        if os.environ.get("FAKE_UNREACHABLE"): sys.exit("ssh failed")
        n = S / "polls"; k = int(n.read_text()) + 1 if n.exists() else 1; n.write_text(str(k))
        out("RUNNING\nserving" if k < 3 else "DONE\n== Done")
    elif "tar czf" in script:
        subprocess.run(["tar", "czf", str(S / "out.tgz"), "-C", str(S / "podfiles"), "."], check=True); out("")
    else: sys.exit("unexpected: " + script)
elif cmd == "scp": shutil.copy(S / "out.tgz", a[2])
elif cmd == "rm": (S / "pod").unlink(missing_ok=True); (S / "removed").write_text(a[0])
elif cmd == "ps": print("[]")
'''
# `python` for the steps: installs nothing, and "downloads" the test sets from the fixture instead of the internet.
FAKE_PYTHON = r'''#!/bin/sh
case "$*" in
  "-m pip install"*) exit 0;;
  *fetch_eval_sets.py*) mkdir -p data/processed && cp "$FAKE_STATE"/data/* data/processed/; exit 0;;
esac
exec PYTHON "$@"
'''


def exe(path: Path, text: str):
    path.write_text(text.replace("PYTHON", sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def pod_results(state: Path, accuracy_edit=None):
    """What a finished pod leaves behind: a real run directory over 4 x 6 problems, in evaluate.py's format."""
    from make_demo_run import build
    from plot_figures import budget_figure
    run = state / "podfiles" / "results" / "baseline-gpu"
    build(run, state / "data")
    if accuracy_edit:
        s = json.loads((run / "summary.json").read_text())
        s["sets"]["gsm8k"]["accuracy"] = accuracy_edit
        (run / "summary.json").write_text(json.dumps(s))
    budget_figure(run)
    off = shutil.copytree(run, run.with_name("baseline-gpu-nothink"))
    (off / "thinking_budget.png").unlink()
    logs = state / "podfiles" / "logs"
    logs.mkdir()
    (logs / "baseline.exit").write_text("0\n")
    (logs / "baseline.log").write_text("== Done\n")


@pytest.fixture
def github(tmp_path):
    """A checkout with a bare `origin`, stand-in commands on PATH, and a runner for the workflow's steps."""
    state, bin_dir, home = tmp_path / "state", tmp_path / "bin", tmp_path / "home"
    for d in (state, bin_dir, home):
        d.mkdir()
    exe(bin_dir / "lium", FAKE_LIUM)
    exe(bin_dir / "python", FAKE_PYTHON)
    exe(bin_dir / "sleep", "#!/bin/sh\nexit 0\n")
    exe(bin_dir / "ssh-keygen", "#!/bin/sh\nexit 0\n")
    work = tmp_path / "work"
    work.mkdir()
    for name in ("src", "scripts", "README.md", "pyproject.toml"):
        src = ROOT / name
        (shutil.copytree if src.is_dir() else shutil.copy)(src, work / name)
    (work / "results").mkdir()
    (work / ".gitignore").write_text("data/\npod/\n*.json\n!results/**\n*.txt\nout.tgz\n__pycache__/\n*.so\n")
    genv = dict(os.environ, HOME=str(home), GIT_CONFIG_GLOBAL=str(home / ".gitconfig"), GIT_CONFIG_NOSYSTEM="1")
    git = lambda *a, cwd=work: subprocess.run(["git", *a], cwd=cwd, env=genv, check=True, capture_output=True, text=True).stdout
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(tmp_path / "origin.git")], check=True, env=genv)
    git("init", "-q", "-b", "main")
    git("config", "user.name", "t"); git("config", "user.email", "t@example.invalid")
    git("add", "-A"); git("commit", "-q", "-m", "start")
    git("remote", "add", "origin", str(tmp_path / "origin.git")); git("push", "-q", "origin", "main")

    def run(secret="key", limit="0", **fake):
        job = yaml.safe_load((ROOT / ".github/workflows/gpu-baseline-lium.yml").read_text())["jobs"]["baseline"]
        assert job["defaults"]["run"]["shell"] == "bash"
        env_file = tmp_path / "github_env"
        env_file.write_text("")
        env = genv | {"PATH": f"{bin_dir}:{os.environ['PATH']}", "FAKE_STATE": str(state), "GITHUB_ENV": str(env_file),
                      "LIUM_API_KEY": secret, "POD_NAME": "q4lab-1", "GPU": "H100", "MAX_PRICE": "3.50", "BUDGET": "10",
                      "LIMIT": limit, "IMAGE": "vllm/vllm-openai:qwen4", "GITHUB_REF_NAME": "main", "GITHUB_RUN_ID": "1",
                      "PYTHONPATH": str(work / "src")} | fake
        failed, log = False, {}
        for step in job["steps"]:
            if "run" not in step:
                continue
            cond = str(step.get("if", ""))
            env |= dict(line.split("=", 1) for line in env_file.read_text().splitlines())
            if (failed and "always()" not in cond) or ("env.POD" in cond and not env.get("POD")):
                continue
            p = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]], cwd=work, env=env,
                               capture_output=True, text=True, timeout=120)
            log[step["name"]] = p.stdout + p.stderr
            failed |= p.returncode != 0
        calls = [json.loads(x) for x in (state / "calls.log").read_text().splitlines()] if (state / "calls.log").exists() else []
        published = git("log", "-1", "--format=%s", cwd=tmp_path / "origin.git").strip()
        return failed, log, calls, published
    return run, state, work, git


def rented(state):
    return (state / "pod").exists()


def test_full_run_rents_the_right_node_and_publishes(github):
    run, state, work, git = github
    pod_results(state)
    failed, log, calls, published = run()
    assert not failed, log
    ups = [c for c in calls if c[0] == "up"]
    assert [c[1] for c in ups] == ["bad-start", "good-node"]                 # unusable nodes skipped, a failed start retried
    assert ups[1][ups[1].index("--image") + 1] == "vllm/vllm-openai:qwen4"
    assert ups[1][ups[1].index("--ttl") + 1] == "285m"                       # $10 at $2.10 per GPU-hour, not 8 x that
    assert not rented(state) and (state / "removed").read_text() == "q4lab-1"
    assert published == "Add GPU baseline results (Lium H100, workflow run 1)"
    readme = (work / "README.md").read_text()
    assert "| GSM8K | 12 | **91.7%** | 64.6 - 98.5 | 106 | **91.7%** |" in readme
    assert "results/baseline-gpu/thinking_budget.png" in readme and "**What thinking buys:** +0.0 points" in readme
    committed = git("ls-tree", "-r", "--name-only", "main")
    assert "results/baseline-gpu/samples_gsm8k.jsonl" in committed and "results/baseline-gpu-nothink/summary.json" in committed


def test_tampered_results_are_not_published(github):
    run, state, work, _ = github
    pod_results(state, accuracy_edit=0.99)
    failed, log, _, published = run()
    assert failed and published == "start" and not rented(state)
    assert "summary_mismatch" in log["Publish the results"]


@pytest.mark.parametrize("fake,step", [({"FAKE_START_FAILS": "1"}, "Copy the repository to the pod and start the baseline"),
                                       ({"FAKE_UNREACHABLE": "1"}, "Publish the results")])
def test_a_broken_pod_is_removed_and_nothing_is_published(github, fake, step):
    run, state, _, _ = github
    pod_results(state)
    failed, log, calls, published = run(**fake)
    assert failed and step in log and published == "start"
    assert not rented(state), "the pod must be removed whatever happens"
    assert sum(c[0] == "exec" and "echo RUNNING" in c[-1] for c in calls) <= 8     # gives up instead of paying to wait


def test_nothing_is_rented_without_a_key_or_a_free_node(github):
    run, state, _, _ = github
    pod_results(state)
    failed, _, calls, _ = run(secret="")
    assert failed and not any(c[0] == "up" for c in calls)
    failed, log, calls, _ = run(FAKE_SOLD_OUT="1")
    assert failed and not any(c[0] == "up" for c in calls)
    assert "No suitable H100 is free" in log["Pick the cheapest suitable node"]


def test_a_partial_run_is_not_committed(github):
    run, state, _, _ = github
    pod_results(state)
    failed, log, _, published = run(limit="20")
    assert not failed and published == "start" and "not committed" in log["Publish the results"]
