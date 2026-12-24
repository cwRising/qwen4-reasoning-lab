#!/usr/bin/env python3
"""Run the real GRPO training loop on a CPU, on a task a small model can learn, and check that it learns.

    pip install torch transformers trl peft datasets aiohttp matplotlib
    python scripts/cpu_grpo_check.py --out runs/cpu-grpo                 # about 10 minutes on 4 cores
    python scripts/cpu_grpo_check.py --out runs/try --updates 2          # does it run at all

.github/workflows/training-check.yml runs it on GitHub's machines whenever the training code changes.

scripts/train_grpo.py runs as it is: TRL's AsyncGRPOTrainer, this repository's rewards and checks, configs/grpo.yaml, new
adapters published to the server while it generates, a checkpoint and the log at the end. Only three things differ:

  * the model is Qwen3-0.6B, from the same family and with the same thinking tags, in the direct mode;
  * the task is adding two 2-digit numbers in at most 48 tokens. The model can add, but it writes too much and is cut off, so
    most of its answers earn nothing at first. What there is to learn is a shorter right answer;
  * two parts that need a GPU run on the CPU: vLLM (cpu_vllm_standin.py: same HTTP API, real sampling and log-probabilities)
    and FlashAttention (below).

It shows that rollouts, rewards, loss, adapter sync, checkpoints and logging work together and that the reward goes up. It says
nothing about how well Qwen4 will learn.

The learning rate is low and the run short on purpose. TRL drops a group when its 8 answers all earn the same. At 1e-4 nearly all are
right after 2 to 4 updates, at 2e-5 after about 9; from then on, an update waits for minutes until a mixed group comes along.
"""
import argparse
import json
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
MODEL, REVISION = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
MAX_TOKENS = 48
KEPT = ("step", "rewards/correctness_reward/mean", "rewards/format_reward/mean", "completions/mean_length", "completions/clipped_ratio", "frac_zero_std_groups",
        "sampling/sampling_logp_difference/mean", "sampling/sampling_logp_difference/max", "sampling/masked_mean", "entropy", "loss",
        "sample/staleness_mean", "batch/samples_per_step", "num_tokens")
LORA = r"model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)"


class CpuFlashAttention:
    """FlashAttention's variable-length call: query i of a segment sees that segment's keys up to its own, aligned at the end."""

    @staticmethod
    def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale=None, **_):
        import torch
        from torch.nn.functional import scaled_dot_product_attention
        k, v = (x.repeat_interleave(q.shape[1] // x.shape[1], dim=1) for x in (k, v))     # grouped-query attention
        out, starts = [], zip(cu_seqlens_q[:-1].tolist(), cu_seqlens_q[1:].tolist(), cu_seqlens_k[:-1].tolist(), cu_seqlens_k[1:].tolist())
        for q0, q1, k0, k1 in starts:
            mask = torch.ones(q1 - q0, k1 - k0, dtype=torch.bool).tril((k1 - k0) - (q1 - q0))
            out.append(scaled_dot_product_attention(*(x.transpose(0, 1) for x in (q[q0:q1], k[k0:k1], v[k0:k1])), attn_mask=mask,
                                                    scale=softmax_scale).transpose(0, 1))
        return torch.cat(out)


def write_inputs(work: Path, model_path: str, port: int, a) -> Path:
    """Training rows in the project's own format, and configs/grpo.yaml with the few values a small CPU run needs."""
    from qwen4lab.data import make_example
    from qwen4lab.prompts import build_messages
    rng = random.Random(a.seed)
    pairs = [(x, y) for x in range(10, 100) for y in range(10, 100)]
    rows = [make_example(id=f"sum-{x}-{y}", source="sums", category="addition", difficulty="two_digits", kind="math",
                         problem=f"What is {x} + {y}?", answer=str(x + y)) for x, y in rng.sample(pairs, 2000)]
    # answer_cap, as from sample_rft.py --shorten: no tighter than the token limit here, but TRL has to hand it to the rewards
    (work / "sums.jsonl").write_text("".join(json.dumps(r | {"prompt": build_messages(r), "answer_cap": MAX_TOKENS}) + "\n" for r in rows))
    cfg = yaml.safe_load((ROOT / "configs/grpo.yaml").read_text())
    cfg |= {"model_id": model_path, "tokenizer": {"repo": model_path}, "train_file": str(work / "sums.jsonl"), "output_dir": str(work / "grpo")}
    cfg["lora"]["target_modules"] = LORA
    cfg["trainer"] |= {
        "vllm_server_base_url": f"http://127.0.0.1:{port}", "use_cpu": True, "bf16": False, "dtype": "float32", "gradient_checkpointing": False,
        "chat_template_kwargs": {"reasoning_effort": "high", "enable_thinking": False}, "max_completion_length": MAX_TOKENS,
        "max_steps": a.updates, "save_steps": a.updates, "weight_sync_steps": 1, "max_staleness": 2, "learning_rate": a.lr,
        "token_budget": a.token_budget, "gradient_accumulation_steps": 2, "max_concurrent_rollouts": 32}
    (work / "grpo.yaml").write_text(yaml.safe_dump(cfg))
    return work / "grpo.yaml"


def get(port: int, path: str):
    from urllib.request import urlopen
    return json.load(urlopen(f"http://127.0.0.1:{port}{path}", timeout=5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--token-budget", type=int, default=768, help="per backward pass; two make an update")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2, help="for each of the two processes")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import torch
    import transformers
    import trl
    import trl.trainer.async_grpo_trainer as async_grpo
    from huggingface_hub import snapshot_download

    import train_grpo
    torch.set_num_threads(a.threads)
    async_grpo._flash_attn = lambda: CpuFlashAttention
    async_grpo.get_peak_flops_per_device = lambda *_: None          # looks up the GPU's name for a utilisation metric
    model_path = snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.json", "*.txt", "*.safetensors"])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    work = Path(tempfile.mkdtemp(prefix="cpu-grpo-"))
    server = subprocess.Popen([sys.executable, str(ROOT / "scripts/cpu_vllm_standin.py"), model_path, "--port", str(port),
                               "--threads", str(a.threads), "--max-batch", "32", "--seed", str(a.seed)])
    started = time.time()
    try:
        config = write_inputs(work, model_path, port, a)
        sys.argv = ["train_grpo.py", "--config", str(config), "--train-mode", "off", "--strict"]
        train_grpo.main()
        served = get(port, "/served")
    finally:
        server.terminate()

    state = work / "grpo/trainer_state.json"
    log = [h for h in json.loads(state.read_text())["log_history"] if "rewards/correctness_reward/mean" in h]
    right, tokens = ([h[k] for h in log] for k in ("rewards/correctness_reward/mean", "completions/mean_length"))
    before, after = (right[0], tokens[0]), (sum(right[-2:]) / 2, sum(tokens[-2:]) / 2)      # update 1 uses the untouched model's answers
    solved = log[-1]["frac_zero_std_groups"] >= 0.9           # then train_grpo.py may have ended the run early
    assert len(log) == a.updates or solved, f"{len(log)} of {a.updates} updates logged a reward"
    assert (work / "grpo/final_adapter/adapter_model.safetensors").exists() and (solved or (work / f"grpo/checkpoint-{a.updates}").exists())
    adapters = sorted((k for k in served if k.startswith("trl-policy-v")), key=lambda k: int(k.rsplit("v", 1)[1]))
    assert len(adapters) > 1 or a.updates < 4, f"the server answered with {list(served)}: new adapters never reached it"
    a.out.mkdir(parents=True, exist_ok=True)
    history = {"log_history": [{k: round(h[k], 5) for k in KEPT if h.get(k) is not None} for h in log]}     # as in trainer_state.json
    (a.out / "history.json").write_text("{\"log_history\": [\n" + ",\n".join(map(json.dumps, history["log_history"])) + "\n]}\n")
    (a.out / "summary.json").write_text(json.dumps({
        "what": "scripts/train_grpo.py on a CPU: Qwen3-0.6B, direct mode, two-digit additions in at most 48 tokens",
        "model": MODEL, "revision": REVISION, "args": {k: v for k, v in vars(a).items() if k != "out"},
        "updates": len(log), "minutes": round((time.time() - started) / 60, 1), "answers_generated": sum(served.values()),
        "adapters_served": len(adapters), "right_before": round(before[0], 3), "right_last_2_updates": round(after[0], 3),
        "tokens_before": round(before[1], 1), "tokens_last_2_updates": round(after[1], 1),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "trl": trl.__version__}}, indent=2) + "\n")
    shutil.rmtree(work)
    print("SUMMARY", json.dumps(json.loads((a.out / "summary.json").read_text())))
    print("HISTORY", json.dumps(history))
    print(f"{len(log)} updates, {len(adapters)} adapters served; right answers {before[0]:.0%} -> {after[0]:.0%}, "
          f"tokens per answer {before[1]:.0f} -> {after[1]:.0f}")
    if a.updates >= 8:
        assert after[0] - before[0] >= 0.2, "the reward did not rise: the loop runs but does not learn"
    print("GRPO loop OK")


if __name__ == "__main__":
    main()
