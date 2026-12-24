### First run on the real model, thinking

Model `Qwen4-35B-A3B-UD-IQ2_XXS` via `http://127.0.0.1:8081/v1` (served model: `Qwen4-35B-A3B-UD-IQ2_XXS`).
Sampling: temperature 1.0, top-p 0.95, top-k 20, max 8192 completion tokens, 1 sample(s) per problem, reasoning effort `high`.
Run 2026-12-24T03:33:45+00:00 -> 2026-12-24T03:33:45+00:00 at commit `2efda88e2b8d`; 36 of the answers come from earlier sessions of the same run.
Hardware: 4 CPU cores (Intel Xeon at 2.30 GHz), 15 GB of memory, no GPU; checkpoint `unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_XXS (2-bit)`; llama.cpp 1d113fe.

| benchmark | problems | accuracy (%) | 95% CI (%) | format ok (%) | thinking truncated (%) | hit max tokens (%) | request errors (%) | mean completion tokens |
|---|---|---|---|---|---|---|---|---|
| gsm8k | 12 | 100.0 | [75.8, 100.0] | 100.0 | 0.0 | 0.0 | 0.0 | 240 |
| math500 | 12 | 91.7 | [64.6, 98.5] | 91.7 | 8.3 | 8.3 | 0.0 | 1337 |
| arc_challenge | 12 | 100.0 | [75.8, 100.0] | 100.0 | 0.0 | 0.0 | 0.0 | 138 |

CI: 95% interval over problems (Wilson with one answer per problem, bootstrap with several). Failed requests and truncated thinking are scored as wrong.
**Partial run:** only the first 12 problems of each benchmark (--limit).
