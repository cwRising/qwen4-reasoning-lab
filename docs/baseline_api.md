# Gate 1a - base-model baseline through a hosted API (no GPU needed)

> The main route is the GPU baseline (README, *Reproduce*: one click on a Lium GPU, or `bash scripts/gpu_baseline.sh`
> on any GPU machine). This page is the fallback when no GPU is available.

**Why this gate exists.** The first Lium credit request was declined because the repository did not yet show a
working baseline evaluation with results. That is a reasonable bar: a baseline is the cheapest proof that the
pipeline runs on the real model, and its numbers decide where training can help at all. Qwen4-35B-A3B is served by
hosted OpenAI-compatible APIs (for example [OpenRouter](https://openrouter.ai/qwen/qwen4-35b-a3b)), and
`scripts/evaluate.py` talks to any such endpoint, so the full baseline on all four official test sets can be run
for a few dollars, before any GPU credit.

## What it shows, and what it does not

| Shows | Does not show |
|---|---|
| data preparation, prompts, answer extraction, verifiers and statistics work end to end on the real model | the baseline for the paired base-vs-tuned comparison |
| base accuracy per benchmark with 95% CIs, from the official test sets | anything about training (no GPU stage has run) |
| how long the model thinks and how often it hits the token limit, which calibrates the budget | that the local vLLM serving flags behave the same |
| which benchmarks have headroom, and which are saturated and become regression guards | |

The hosted provider's serving stack (weight precision, kernels, template defaults) is not the local vLLM setup, and
LoRA adapters cannot be served there. Gate 1 therefore still re-runs the base model under the exact flags later used
for the tuned adapters; the difference between Gate 1a and Gate 1 is reported too.

## Steps

**0. Install** (any machine, CPU is fine): `pip install -e ".[test]" datasets`

**1. Test sets only.**

```bash
python scripts/prepare_data.py --eval-only
```

Or, without Hugging Face (recommended where huggingface.co is blocked or slow):

```bash
python scripts/fetch_eval_sets.py
```

It downloads the original upstream releases those datasets were built from (GitHub and AI2's S3 bucket; the ARC zip
is ~680 MB), checks every file against a pinned sha256, and normalises them with the same code. Expected output:
GSM8K 1,319, MATH-500 500, ARC-Challenge 1,172, LogiQA 651 problems, none skipped.

Either command writes `data/processed/eval_{gsm8k,math500,arc_challenge,logiqa}.jsonl` and `manifest_eval.json`. The eval files
are byte-identical to the ones the full `prepare_data.py` writes, so later runs score the same problems.
Expected sizes before normalisation: GSM8K 1,319, MATH-500 500, ARC-Challenge 1,172, LogiQA 651 (rows with an
unparseable gold label are dropped and counted). If huggingface.co is unreachable from your network, set
`HF_ENDPOINT` to a mirror first (for example `export HF_ENDPOINT=https://hf-mirror.com`). If a dataset fails to load
(the ARC and LogiQA ids are marked unverified), fix it in `configs/data.yaml`; a `revision:` key there is passed to
`load_dataset`.

**2. API key.** Create a key, give it a spend limit in the provider's dashboard, and keep it in an environment variable:
`export OPENROUTER_API_KEY=...`. `evaluate.py` reads it with `--api-key-env` and never writes it to the output
directory; do not pass a key with `--api-key`, and never commit it.

**3. Pin one provider.** A router may send requests to different upstream providers with different precision.
Open the model's *Providers* page, pick one (prefer BF16, or the highest precision offered), and pin it so every
request is served by the same stack. `summary.json` records the provider that served each benchmark
(`provider_counts`), so a mixed run is visible.

**4. Smoke test** (20 problems per benchmark, typically well under $1):

```bash
python scripts/evaluate.py \
  --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY \
  --model qwen/qwen4-35b-a3b --reasoning-effort "" \
  --extra-body '{"reasoning": {"effort": "high"}, "provider": {"only": ["<provider-slug>"], "allow_fallbacks": false, "require_parameters": true}}' \
  --concurrency 8 --max-retries 6 --limit 20 --save-reasoning --out results/smoke-api
```

`--reasoning-effort ""` turns off the vLLM-only `chat_template_kwargs`; the hosted API's own reasoning knob goes in
`--extra-body`. Pass when: request errors are 0 on every benchmark; format rate is above 0.9; `provider_counts`
shows the single provider you pinned; and in three `samples_*.jsonl` records the `reasoning` field is non-empty
(thinking is on) and `output` ends in `\boxed{...}`. `results/smoke-api/` is git-ignored.

**5. Estimate the cost** before the full run:
`cost ~= sum over benchmarks of (problems x mean_completion_tokens) x output price per token`.
Take `mean_completion_tokens` per benchmark from the smoke test's `summary.json` (MATH-500 thinks much longer than
GSM8K) and the live output price from the provider page. For example, ~3,640 problems x 4,000 tokens is ~14.6M
output tokens, about $5 at $0.36 per million; input tokens are negligible.

**6. Full run.** Same command without `--limit` and `--save-reasoning`, into the directory that will be published:

```bash
python scripts/evaluate.py \
  --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY \
  --model qwen/qwen4-35b-a3b --reasoning-effort "" \
  --extra-body '{"reasoning": {"effort": "high"}, "provider": {"only": ["<provider-slug>"], "allow_fallbacks": false, "require_parameters": true}}' \
  --concurrency 8 --max-retries 6 --out results/baseline-api
```

Samples are written as they arrive. If the run stops, or any benchmark reports request errors, re-run the **identical**
command with `--resume` added: finished samples are kept and only missing or failed ones are requested. Repeat until
every benchmark shows `errors=0.000`. Do not change any sampling flag between resumed runs.

**7. Publish.**

```bash
python scripts/verify_run.py results/baseline-api --data-dir data/processed   # publish gate; must pass first
python scripts/results_table.py results/baseline-api \
  --title "Qwen4-35B-A3B base model, hosted API (Gate 1a)" --out results/baseline-api/RESULTS.md
```

Commit `results/baseline-api/` (`summary.json`, `samples_*.jsonl`, `RESULTS.md`); without `--save-reasoning` the
files are a few MB. Then update the repository so a reviewer sees the result in the first screen:

* README: replace the "no results" note in **Status** with a short **Results** section containing the table and a
  link to `results/baseline-api/`; mark Gate 1a done in **Roadmap**; update **Limitations** and the status badge.
* `docs/compute_budget.md`: replace the assumed completion lengths with the measured `mean_completion_tokens`, and
  re-derive the sampling GPU-hours with the formula there.
* `docs/research_plan.md`: a benchmark that is already near its ceiling becomes a regression guard, not a target.
* `docs/lium_application.md`: fill in the bracketed baseline numbers, then re-apply.

Report the numbers as they come out, including a benchmark where the model does badly because of the prompt
format or the token limit; that is exactly what the format, truncation and cutoff columns are for.
