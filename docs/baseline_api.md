# Baseline through a hosted API, without a GPU

The main route is the GPU baseline: one click on a Lium GPU, or `bash scripts/gpu_baseline.sh` on any GPU machine (see the
README). This page is the alternative when no GPU is at hand. `scripts/evaluate.py` talks to any OpenAI-compatible endpoint,
for example [OpenRouter](https://openrouter.ai/qwen/qwen4-35b-a3b).

It gives the base model's accuracy on all four test sets, and how much it writes. It cannot replace the GPU baseline in the
final comparison: a hosted server may use other weights precision and other defaults, and it cannot serve our adapters.

## Steps

**1. Install and fetch the test sets.** The ARC archive is about 680 MB.

```bash
pip install -e ".[test]"
```

```bash
python scripts/fetch_eval_sets.py
```

**2. Make an API key** with a spend limit, and keep it in an environment variable. `evaluate.py` reads it from there and never
writes it into the results. Never commit it, and do not pass it with `--api-key`.

```bash
export OPENROUTER_API_KEY=...
```

**3. Pick one provider** on the model's *Providers* page, preferably one that serves BF16, and put its name into the commands
below. Otherwise requests may go to several servers with different precision. The results record who answered.

**4. Smoke test**, 20 problems per benchmark:

```bash
python scripts/evaluate.py \
  --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY \
  --model qwen/qwen4-35b-a3b --reasoning-effort "" \
  --extra-body '{"reasoning": {"effort": "high"}, "provider": {"only": ["<provider>"], "allow_fallbacks": false, "require_parameters": true}}' \
  --concurrency 8 --max-retries 6 --limit 20 --save-reasoning --out results/smoke-api
```

`--reasoning-effort ""` turns off a vLLM-only setting; the hosted API's own switch goes into `--extra-body`. Go on when no
request failed, more than 90% of the answers have the right format, and `reasoning` is filled in `samples_*.jsonl`.

**5. Estimate the cost.** Multiply `mean_completion_tokens` in `results/smoke-api/summary.json` by the number of problems in each
benchmark and the provider's price for output tokens. In our first run the model wrote a few hundred tokens per answer, and about
2,000 on LogiQA, which would put all 3,642 problems at well under $5.

**6. Full run.** The same command without `--limit` and `--save-reasoning`, and with `--out results/baseline-api`. If requests fail
or the run stops, repeat it with `--resume`: finished answers are kept.

For the direct mode, use `"reasoning": {"effort": "none"}`, `--temperature 0.7 --top-p 0.8 --presence-penalty 1.5` and
`--out results/baseline-api-nothink`.

**7. Check and publish.**

```bash
python scripts/verify_run.py results/baseline-api --data-dir data/processed
```

```bash
python scripts/results_table.py results/baseline-api --title "Qwen4-35B-A3B, hosted API" --out results/baseline-api/RESULTS.md
```

```bash
python scripts/update_readme_results.py results/baseline-api
```

Then commit the directory, whatever the numbers are.
