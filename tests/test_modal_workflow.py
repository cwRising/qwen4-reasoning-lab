"""The Modal workflow and the commands it calls (start/wait/cancel), without Modal: a stand-in module answers for it."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/gpu-baseline-modal.yml").read_text())
STEPS = {s.get("name", s.get("uses")): s for s in WORKFLOW["jobs"]["run"]["steps"]}


def test_only_a_person_starts_it():
    assert list(WORKFLOW[True]) == ["workflow_dispatch"]         # YAML reads `on` as True; no push trigger spends money


def test_the_token_stays_in_secrets():
    env = WORKFLOW["jobs"]["run"]["env"]
    assert env["MODAL_TOKEN_ID"] == "${{ secrets.MODAL_TOKEN_ID }}" and env["MODAL_TOKEN_SECRET"] == "${{ secrets.MODAL_TOKEN_SECRET }}"
    text = (ROOT / ".github/workflows/gpu-baseline-modal.yml").read_text()
    assert "set -x" not in text and "echo $MODAL_TOKEN" not in text and "${{ inputs" not in "".join(
        s.get("run", "") for s in STEPS.values())                 # inputs reach scripts as variables, never as code


def test_gpus_are_stopped_when_the_workflow_stops_early():
    step = STEPS["Stop the GPUs"]
    assert "cancelled()" in step["if"] and "failure()" in step["if"] and "cancel --record run.json" in step["run"]


def test_results_are_recomputed_before_they_are_committed():
    run = STEPS["Recompute, then commit"]["run"]
    assert run.index("fetch_eval_sets.py") < run.index("verify_run.py") < run.index("git commit")


def load(fake):
    sys.modules["modal"], sys.modules["modal.exception"] = fake, fake.exception
    try:
        spec = importlib.util.spec_from_file_location("modal_baseline_t", ROOT / "scripts/modal_baseline.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules.pop("modal")                                    # the script runs without the app definition
        spec.loader.exec_module(m)
        m.modal = fake
        return m
    finally:
        sys.modules.pop("modal", None)


def fake_modal(outcomes, cancelled):
    exc = types.SimpleNamespace()
    exc.Error = type("Error", (Exception,), {})
    exc.TimeoutError = type("TimeoutError", (exc.Error,), {})
    exc.FunctionTimeoutError = type("FunctionTimeoutError", (exc.TimeoutError,), {})
    exc.OutputExpiredError = type("OutputExpiredError", (exc.TimeoutError,), {})
    raises = {"running": exc.TimeoutError, "time limit": exc.FunctionTimeoutError, "crash": RuntimeError}

    class Call:
        def __init__(self, call_id):
            self.call_id = call_id

        def get(self, timeout=None):
            if outcomes[self.call_id] != "done":
                raise raises[outcomes[self.call_id]]("boom")

        def cancel(self, terminate_containers=False):
            cancelled.append((self.call_id, terminate_containers))

    exception = types.ModuleType("modal.exception")
    exception.__dict__.update(vars(exc))
    return types.SimpleNamespace(exception=exception, FunctionCall=types.SimpleNamespace(from_id=Call))


@pytest.mark.parametrize("outcomes, code", [({"a": "done", "b": "done"}, 0), ({"a": "done", "b": "crash"}, 1),
                                            ({"a": "time limit", "b": "done"}, 1)])
def test_wait_ends_when_every_gpu_has_ended(tmp_path, outcomes, code, capsys):
    m = load(fake_modal(outcomes, []))
    record = tmp_path / "run.json"
    record.write_text(json.dumps({"run": "r", "calls": {"H200": "a", "B200": "b"}, "hours": 1}))
    with pytest.raises(SystemExit) as e:
        m.wait(types.SimpleNamespace(record=str(record), every=0))
    assert e.value.code == code
    assert "H200:" in capsys.readouterr().out


def test_a_running_call_is_not_taken_for_a_finished_one():
    m = load(fake_modal({"a": "running", "b": "time limit"}, []))
    assert m.call_state("a") == "running" and m.call_state("b") == "failed: time limit"


def test_cancel_stops_every_call(tmp_path):
    cancelled = []
    m = load(fake_modal({"a": "running", "b": "running"}, cancelled))
    record = tmp_path / "run.json"
    record.write_text(json.dumps({"run": "r", "calls": {"H200": "a", "L40S:2": "b"}, "hours": 1}))
    m.cancel(types.SimpleNamespace(record=str(record)))
    assert cancelled == [("a", True), ("b", True)]
