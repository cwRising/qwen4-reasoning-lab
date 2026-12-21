# Results

**No results yet.** This directory will contain, per run: `summary.json`, `samples_<benchmark>.jsonl` (every model output
with its score) and the paired comparison table produced by `scripts/compare_results.py`.

Reporting rules: all four benchmarks are always reported (including regressions), with sample counts, 95% bootstrap CIs on
paired differences and exact McNemar p-values; checkpoints are chosen on the validation split only; failed and null
runs are published too.
