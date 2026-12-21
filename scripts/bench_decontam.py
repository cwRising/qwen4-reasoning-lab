#!/usr/bin/env python3
"""Measure (not assume) the speed-up of the C++ n-gram accelerator on synthetic text."""
import argparse
import random
import time

from qwen4lab import fastngram


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=200_000)
    ap.add_argument("--test", type=int, default=5_000)
    ap.add_argument("--words", type=int, default=60)
    ap.add_argument("-n", type=int, default=13)
    a = ap.parse_args()
    rng = random.Random(0)
    vocab = [f"w{i}" for i in range(5000)]
    gen = lambda: " ".join(rng.choice(vocab) for _ in range(a.words))
    test, train = [gen() for _ in range(a.test)], [gen() for _ in range(a.train)]

    t = time.perf_counter(); py = fastngram.overlap_flags_python(test, train, a.n); t_py = time.perf_counter() - t
    print(f"python : {t_py:7.2f}s  ({a.train} train x {a.test} test, {a.words} words each, n={a.n})")
    if not fastngram.native_available():
        print("native : not built (run scripts/build_native.sh)")
        return
    t = time.perf_counter(); nat = fastngram.overlap_flags_native(test, train, a.n); t_nat = time.perf_counter() - t
    print(f"native : {t_nat:7.2f}s  speed-up x{t_py / t_nat:.1f}   results identical: {py == nat}")


if __name__ == "__main__":
    main()
