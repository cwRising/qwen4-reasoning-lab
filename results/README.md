# Results

| directory | what | status |
|---|---|---|
| [`verifier-audit/`](verifier-audit/RESULTS.md) | grader audit on the four official test sets (CPU, `scripts/audit_verifier.py`) | done |
| `baseline-gpu/` | base model on the four test sets, on a GPU (`scripts/gpu_baseline.sh`, or the Lium workflow) | pending its first GPU run |
| `sft/`, `grpo/` | the two training arms, and their paired comparison tables (`scripts/compare_results.py`) | Gates 2-3 |

Each run of `scripts/evaluate.py` writes one directory:

| file | contents |
|---|---|
| `summary.json` | per-benchmark accuracy, 95% bootstrap CI, format / truncation / cutoff / request-error rates, mean completion tokens, serving provider; the exact arguments (API key redacted), git commit, package versions and sha256 of every test file |
| `samples_<benchmark>.jsonl` | every model output with its gold answer and score (`--save-reasoning` adds the thinking text) |
| `environment.json` | GPU runs: GPU, driver, vLLM/torch versions, checkpoint, reasoning parser, KV-cache flags, the exact serve command, wall time and throughput |
| `RESULTS.md` | the markdown table from `scripts/results_table.py` |

`smoke*/` directories are git-ignored.

Reporting rules: all four benchmarks are always reported (including regressions), with sample counts, 95% bootstrap CIs
on paired differences and exact McNemar p-values; checkpoints are chosen on the validation split only; failed and null
runs are published too. A run is published only once its request error rate is 0 on every benchmark (re-run with
`--resume` until it is) and `scripts/verify_run.py <run-dir> --data-dir data/processed` has recomputed every
number from the raw `samples_*.jsonl` logs and re-scored every output (see `docs/run_audit.md`).
