### Qwen4-35B-A3B base model on GPU, direct (Gate 1)

Model `Qwen/Qwen4-35B-A3B-FP8` via `http://127.0.0.1:8000/v1` (served model: `Qwen/Qwen4-35B-A3B-FP8`).
Sampling: temperature 0.7, top-p 0.8, top-k 20, max 16384 completion tokens, 1 sample(s) per problem, reasoning effort `off`.
Run 2026-12-24T07:59:46+00:00 -> 2026-12-24T08:02:12+00:00 at commit `08809fdec6f9`.
Hardware: 1x NVIDIA A100-SXM4-80GB (driver 610.43.02); checkpoint `Qwen/Qwen4-35B-A3B-FP8`; vLLM 0.1.dev26393+gf247de72b, reasoning parser `qwen4`, KV cache: vLLM default (model dtype); evaluation wall time 0h02m, 660 completion tokens/s; platform: Thunder Compute, gpu=A100XL.

| benchmark | problems | accuracy (%) | 95% CI (%) | format ok (%) | thinking truncated (%) | hit max tokens (%) | request errors (%) | mean completion tokens |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 50 | 100.0 | [92.9, 100.0] | 100.0 | 0.0 | 0.0 | 0.0 | 238 |
| math500 | 50 | 96.0 | [86.5, 98.9] | 100.0 | 0.0 | 0.0 | 0.0 | 578 |
| arc_challenge | 50 | 100.0 | [92.9, 100.0] | 100.0 | 0.0 | 0.0 | 0.0 | 148 |
| logiqa | 50 | 76.0 | [62.6, 85.7] | 100.0 | 0.0 | 0.0 | 0.0 | 989 |

CI: 95% interval over problems (Wilson with one answer per problem, bootstrap with several). Failed requests and truncated thinking are scored as wrong.
**Partial run:** only the first 50 problems of each benchmark (--limit).
