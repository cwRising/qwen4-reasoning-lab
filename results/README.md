# Results

| Directory | What | Status |
|:--|:--|:--|
| [`cpu-smoke/`](cpu-smoke/README.md), [`cpu-smoke-nothink/`](cpu-smoke-nothink/RESULTS.md) | first run on the real model: 2-bit build on a CPU, 12 problems from each of three benchmarks, thinking and direct | done; a pipeline check, not the baseline |
| [`cpu-grpo/`](cpu-grpo/README.md) | the real GRPO training loop on a small model, without a GPU | done; a check of the code, says nothing about Qwen4 |
| [`gpu-a100-limit50/`](gpu-a100-limit50/RESULTS.md), [`gpu-a100-limit50-nothink/`](gpu-a100-limit50-nothink/RESULTS.md) | the untouched model on the first 50 problems of each benchmark, thinking and direct, FP8 checkpoint on one A100 (Thunder Compute) | done; 200 of 3,642 problems |
| [`verifier-audit/`](verifier-audit/RESULTS.md) | the graders against 44,986 answers whose verdict is known | done |
| [`data-audit/`](data-audit/summary.json) | what overlapped the test sets in 23,468 training rows, and the ids that were dropped | done |
| `baseline-gpu/`, `baseline-gpu-nothink/` | the untouched model on all 3,642 problems, in both modes | needs its GPU run |
| `sft/`, `grpo/` | the two training arms and their comparison with the baseline | Gates 2 to 4 |

Each run of `scripts/evaluate.py` writes one directory:

| File | Contents |
|:--|:--|
| `summary.json` | accuracy with its 95% interval, format, truncation, token-limit and request-error rates, mean tokens; the exact arguments (API key redacted), git commit, package versions, sha256 of every test file |
| `samples_<benchmark>.jsonl` | one record per answer: the model's text, the gold answer, the verdict, the token count (`--save-reasoning` adds the thinking) |
| `environment.json` | hardware, serving software, checkpoint, serve command, wall time, throughput |
| `RESULTS.md` | the table made by `scripts/results_table.py` |

A run is published only after `python scripts/verify_run.py <directory> --data-dir data/processed` has recomputed every number from
the raw answers and graded every answer again ([docs/run_audit.md](../docs/run_audit.md)). How runs are compared:
[docs/statistics.md](../docs/statistics.md).
