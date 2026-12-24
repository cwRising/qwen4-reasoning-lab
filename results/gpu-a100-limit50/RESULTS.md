### Qwen4-35B-A3B base model on GPU, thinking (Gate 1)

Model `Qwen/Qwen4-35B-A3B-FP8` via `http://127.0.0.1:8000/v1` (served model: `Qwen/Qwen4-35B-A3B-FP8`).
Sampling: temperature 1.0, top-p 0.95, top-k 20, max 16384 completion tokens, 1 sample(s) per problem, reasoning effort `high`.
Run 2026-12-24T07:54:56+00:00 -> 2026-12-24T07:59:43+00:00 at commit `08809fdec6f9`.
Hardware: 1x NVIDIA A100-SXM4-80GB (driver 610.43.02); checkpoint `Qwen/Qwen4-35B-A3B-FP8`; vLLM 0.1.dev26393+gf247de72b, reasoning parser `qwen4`, KV cache: vLLM default (model dtype); evaluation wall time 0h04m, 449 completion tokens/s; platform: Thunder Compute, gpu=A100XL.

| benchmark | problems | accuracy (%) | 95% CI (%) | format ok (%) | thinking truncated (%) | hit max tokens (%) | request errors (%) | mean completion tokens |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 50 | 96.0 | [86.5, 98.9] | 100.0 | 0.0 | 0.0 | 0.0 | 290 |
| math500 | 50 | 98.0 | [89.5, 99.6] | 100.0 | 0.0 | 0.0 | 0.0 | 951 |
| arc_challenge | 50 | 100.0 | [92.9, 100.0] | 100.0 | 0.0 | 0.0 | 0.0 | 233 |
| logiqa | 50 | 86.0 | [73.8, 93.0] | 100.0 | 0.0 | 0.0 | 0.0 | 1114 |

CI: 95% interval over problems (Wilson with one answer per problem, bootstrap with several). Failed requests and truncated thinking are scored as wrong.
**Partial run:** only the first 50 problems of each benchmark (--limit).
