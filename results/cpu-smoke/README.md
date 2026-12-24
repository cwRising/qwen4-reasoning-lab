# First run on the real model, without a GPU

A 2-bit build of the released Qwen4-35B-A3B, on a machine with 4 CPU cores, answered the first 12 problems of GSM8K, MATH-500 and
ARC-Challenge, once with thinking and once directly. The run tests the pipeline on the model's own text: chat template, both
modes, answer format, graders, result files and the publish gate.

**It is not the baseline.** 2-bit weights may answer differently from the released ones, and 12 problems say little about accuracy.

LogiQA is not part of this run. It was started and then stopped to save time, before most of its answers were finished: the first
one (right) took 2,154 tokens, and three others were past 1,700, 1,900 and 2,200 tokens without an end.

Results: [thinking](RESULTS.md) · [direct](../cpu-smoke-nothink/RESULTS.md) · every answer, with the thinking and the score:
`samples_*.jsonl` in both directories.

## What ran

| | |
|:--|:--|
| Weights | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), `UD-IQ2_XXS`, revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` |
| sha256 | `a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b` (file 1), `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` (file 2) |
| Server | [llama.cpp](https://github.com/ggml-org/llama.cpp) at `1d113fe07aaf9ab8cd2348b386df10c6df711374` |
| Machine | Intel Xeon at 2.30 GHz, 4 cores, 15 GB of memory, no GPU |
| Time | about two hours for both modes, in several sessions on 24 December 2026 |

## Repeat it

```bash
git clone https://github.com/ggml-org/llama.cpp && git -C llama.cpp checkout 1d113fe07aaf9ab8cd2348b386df10c6df711374
```

```bash
cmake -S llama.cpp -B llama.cpp/build && cmake --build llama.cpp/build -j --target llama-server
```

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad --include "UD-IQ2_XXS/*" --local-dir gguf
```

```bash
llama.cpp/build/bin/llama-server -m gguf/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  --alias Qwen4-35B-A3B-UD-IQ2_XXS --port 8081 -c 55296 -np 6 --reasoning-format deepseek --cache-ram 0 --ctx-checkpoints 0
```

```bash
python scripts/evaluate.py --base-url http://127.0.0.1:8081/v1 --model Qwen4-35B-A3B-UD-IQ2_XXS --reasoning-effort high \
  --sets gsm8k math500 arc_challenge --limit 12 --max-tokens 8192 --concurrency 3 --timeout 7200 --save-reasoning \
  --out results/cpu-smoke
```

For the direct mode: `--reasoning-effort off --out results/cpu-smoke-nothink`. If a session ends early, add `--resume`.
