# Gate 0 - smoke test (target <= $30, stop if exceeded)

Goal: replace every assumption in this repo with an observation *before* spending real credit.

`scripts/gpu_baseline.sh` automates steps 1, 4 and 5 below together with Gate 1 (environment, test sets, serving,
smoke test with pass criteria, full baseline, measured throughput), and the **GPU baseline on Lium** workflow runs it
on a rented GPU in one click. Steps 2, 3, 6 and 7 still need a person.
Use a pod with 2 x H200 in a single node and an image with Qwen4-capable vLLM.

1. **Environment** - `bash scripts/lium_setup.sh`. Pass: `import vllm, trl, peft` works; `nvidia-smi` shows 2 x 141 GB.
2. **Template and tags (CPU is enough)** - `python scripts/check_template.py`.
   Record the real reasoning tags and whether the opening tag is pre-filled in the generation prompt; update
   `reasoning_tags` in `configs/grpo.yaml`, `render_completion` defaults, and `--think-open/--think-close`.
3. **Model structure (CPU, meta device)** - `python scripts/inspect_model.py`.
   Choose `target_modules` / `exclude_modules` in `configs/sft.yaml` and `grpo.yaml` from the printed `nn.Linear` patterns;
   note which large parameters LoRA will *not* touch.
4. **Data** - `python scripts/prepare_data.py`. Pass: manifest written; counts match `configs/data.yaml`; check each
   dataset card's license; fix any dataset id that failed to load (ARC/LogiQA ids are unverified).
5. **Serving + eval smoke** - `scripts/serve_vllm_eval.sh &`, then
   `python scripts/evaluate.py --model Qwen/Qwen4-35B-A3B --limit 20 --out /tmp/smoke`.
   Pass: format rate > 0.9 and request error rate = 0; read 3 raw outputs in `samples_*.jsonl`.
6. **GRPO smoke** - stop the eval server, then `scripts/serve_vllm_grpo.sh &` and
   `python scripts/train_grpo.py --max-steps 20`.
   Pass: log contains `Adapter-only vLLM sync enabled`; no OOM on the trainer GPU; `ratio` ~ 1.0; reward is logged.
   Record seconds/step and tokens/s -> update `docs/compute_budget.md`.
7. **SFT smoke** (only if time/credit allows) - `python scripts/train_sft.py` for ~10 steps on a handful of rows.

If memory does not fit (step 6): lower `token_budget`, then LoRA rank, then try 3 GPUs (1 vLLM + FSDP on 2). If a
step fails for a reason not covered here, record it in `docs/` and stop - do not burn credit debugging on a rented GPU.
