#!/usr/bin/env python3
"""Gate-0 helper (CPU only, no weights downloaded): build Qwen4 on the meta device and list the
module-name patterns, so LoRA `target_modules` / `exclude_modules` are chosen from facts.
"""
import argparse
import re
from collections import Counter

import torch
from transformers import AutoConfig, AutoModelForMultimodalLM


def generalise(name: str) -> str:
    """layers.12.mlp.x -> layers.N.mlp.x so repeated blocks collapse into one line."""
    return re.sub(r"\.\d+", ".N", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    a = ap.parse_args()
    cfg = AutoConfig.from_pretrained(a.model)
    # torch's meta device allocates nothing. accelerate's init_empty_weights builds each tensor on the CPU first
    # and then moves it, which asks for 82 GB for Qwen4's n-gram table alone.
    with torch.device("meta"):
        model = AutoModelForMultimodalLM.from_config(cfg)
    total = sum(p.numel() for p in model.parameters())
    print(f"total parameters: {total/1e9:.1f}B  (BF16 weights ~ {total*2/1e9:.0f} GB)")
    lin = Counter()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            lin[generalise(name)] += 1
    print("\nnn.Linear patterns (LoRA 'all-linear' would wrap these):")
    for pat, n in sorted(lin.items()):
        print(f"  {n:5d}  {pat}")
    big = sorted(((p.numel(), n) for n, p in model.named_parameters() if p.dim() >= 3), reverse=True)[:8]
    print("\nlargest parameters with >=3 dims (e.g. fused experts; not nn.Linear, so NOT wrapped by LoRA 'all-linear'):")
    for numel, n in big:
        print(f"  {numel/1e9:6.2f}B  {generalise(n)}")


if __name__ == "__main__":
    main()
