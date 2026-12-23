"""scripts/audit_verifier.py on a tiny synthetic copy of the four test sets."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_audit_runs_and_agrees(tmp_path):
    from qwen4lab.data import make_example, to_training_row
    data = tmp_path / "data"
    data.mkdir()
    golds = {"gsm8k": ["18", "1234", "0"], "math500": [".0000672", "52_8", r"\frac{1}{2}"],
             "arc_challenge": ["A", "C", "B"], "logiqa": ["D", "A", "B"]}
    for name, answers in golds.items():
        kind = "choice" if name in ("arc_challenge", "logiqa") else "math"
        with (data / f"eval_{name}.jsonl").open("w") as f:
            for i, g in enumerate(answers):
                ex = make_example(id=f"{name}-{i}", source=name, category="c", difficulty="d", kind=kind,
                                  problem=f"P{i}", answer=g, solution=f"so \\boxed{{{g}}}" if kind == "math" else None,
                                  choices=["m_{1} up", "down", "left", "right"] if kind == "choice" else None)
                f.write(json.dumps(to_training_row(ex)) + "\n")
    (data / "manifest_eval.json").write_text(json.dumps({"sha256": {"x": "y"}}))
    out = tmp_path / "audit"
    p = subprocess.run([sys.executable, str(ROOT / "scripts/audit_verifier.py"), "--data-dir", str(data), "--out", str(out)],
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    summary = json.loads((out / "summary.json").read_text())
    assert summary["disagreements"] == 0 and summary["n_problems"] == 12
    variants = {v["variant"] for v in summary["benchmarks"]["math500"]}
    assert {"decimal, last digit changed", "same digits, another base", "reference solution's box"} <= variants
    assert (out / "failures.jsonl").read_text() == ""
    assert "No disagreements." in (out / "RESULTS.md").read_text()
