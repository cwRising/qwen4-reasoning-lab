#!/usr/bin/env bash
# Build the optional C++ accelerator (csrc/ngram_overlap.cpp). Needs g++ or clang++ with C++17.
# Without it everything still works: qwen4lab.fastngram falls back to pure Python.
set -euo pipefail
cd "$(dirname "$0")/.."
CXX="${CXX:-g++}"
OUT="src/qwen4lab/_native/libngram_overlap.so"
mkdir -p "$(dirname "$OUT")"
"$CXX" -O3 -std=c++17 -Wall -Wextra -shared -fPIC -pthread csrc/ngram_overlap.cpp -o "$OUT"
echo "built $OUT"
