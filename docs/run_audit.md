# Publishing a run: the verify_run gate

The evaluation protocol promises four things about every published number: all four official
test sets are reported, failed requests are re-run rather than scored as wrong, the test sets
are the sha256-pinned ones, and the per-problem outputs are public so anyone can check the
arithmetic. `scripts/verify_run.py` is where those promises are enforced, between a finished
run and the README table:

```bash
bash scripts/gpu_baseline.sh                                  # or scripts/evaluate.py ...
python scripts/verify_run.py results/baseline-gpu --data-dir data/processed
python scripts/update_readme_results.py results/baseline-gpu --nothink results/baseline-gpu-nothink   # after both pass
```

Exit code `0` means publishable, `1` means not (every reason is listed), `2` is a usage error.
`--json` prints a machine-readable report; `--out report.json` also writes it to a file.

## What it checks

Per benchmark, from the raw `samples_<set>.jsonl` records — never trusting `summary.json`:

- **Completeness.** Every problem has exactly the requested sample indices (`0..n_samples-1`),
  no duplicates, and consistent source/category/kind/gold answer across its samples. All four
  benchmarks must be present; a `--limit` smoke run is refused as a result.
- **Arithmetic.** Accuracy (mean of per-problem means), its 95% interval, format /
  truncation / token-limit / request-error rates, mean completion tokens, per-category
  numbers and served-model/provider counts are recomputed and must equal `summary.json`.
- **Scoring invariants.** A correct answer is well-formed; truncated thinking and failed
  requests are never scored. With re-grading on (the default), every stored output is
  re-scored with the project's own graders, so a flipped `correct` flag is caught even if the
  summary was edited to match. The one explainable discrepancy — truncated thinking whose
  reasoning text was not saved (`--save-reasoning` off) — is a warning, not an error.
- **Provenance.** With `--data-dir`, each `eval_<set>.jsonl` must hash to the sha256 recorded
  in the summary, and the sample problem ids and gold answers must match that file exactly
  (for a `--limit` run, its first rows). Timestamps must be ordered; a dirty git tree or a
  missing commit hash warns, and blocks under `--strict`.
- **No leaked credentials.** `args.api_key` must be absent or redacted, `args.base_url` must
  not embed credentials, and neither `summary.json` nor `environment.json` may contain a
  credential-shaped string. A run directory is meant to be committed as written.

Bad content never crashes the audit: all problems are collected and reported together, each
with a stable code (`summary_mismatch`, `request_errors_present`, `data_hash_mismatch`, ...)
that scripts can match on.

## Flags

| Flag | Meaning |
|---|---|
| `--data-dir DIR` | enable test-set hash and id/gold-answer checks against `DIR/eval_<set>.jsonl` |
| `--allow-partial` | audit a subset run or `--limit` smoke run anyway |
| `--allow-errors` | accept request errors instead of requiring a `--resume` re-run |
| `--strict` | warnings (dirty tree, unexpected benchmark, ...) also block publication |
| `--no-regrade` | skip re-scoring outputs (e.g. where math-verify is unavailable) |
| `--sets ...` | benchmarks that must all be present (default: the four official sets) |

## Trying it without a GPU

```bash
python scripts/make_demo_run.py /tmp/demo-run --data-dir /tmp/demo-data
python scripts/verify_run.py /tmp/demo-run --data-dir /tmp/demo-data --no-regrade
```

The demo run is synthetic and labelled as such in its summary; it exists so the gate can be
exercised end to end before any GPU time is spent. Its numbers are not model results.

## Why a gate, in one paragraph

Comparable open projects publish a baseline row first, the exact command that reproduces it,
and the full evaluation logs (see e.g. simpleRL-reason's results table, open-r1's
"Reproducing DeepSeek's evaluation results", and DeepScaleR's published evaluation logs).
This project does the same, with one addition: because the headline table is generated from
`summary.json`, the gate recomputes that file from the published per-problem outputs before
the table is allowed to change. A number that cannot be recomputed from public logs does not
get published.
