# Results

**No results yet.** Each run of `scripts/evaluate.py` writes one directory here:

| file | contents |
|---|---|
| `summary.json` | per-benchmark accuracy, 95% bootstrap CI, format / truncation / cutoff / request-error rates, mean completion tokens, serving provider; the exact arguments (API key redacted), git commit, package versions and sha256 of every test file |
| `samples_<benchmark>.jsonl` | every model output with its gold answer and score (`--save-reasoning` adds the thinking text) |
| `RESULTS.md` | the markdown table from `scripts/results_table.py` |

Planned directories: `baseline-api/` (Gate 1a, hosted API, [docs/baseline_api.md](../docs/baseline_api.md)), `base/`
(Gate 1, local vLLM), `sft/`, `grpo/`, plus the paired comparison tables from `scripts/compare_results.py`.
`smoke*/` directories are git-ignored.

Reporting rules: all four benchmarks are always reported (including regressions), with sample counts, 95% bootstrap CIs on
paired differences and exact McNemar p-values; checkpoints are chosen on the validation split only; failed and null
runs are published too. A run is published only once its request error rate is 0 on every benchmark
(re-run with `--resume` until it is).
