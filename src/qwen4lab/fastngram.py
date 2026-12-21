"""n-gram overlap flags with an optional C++ accelerator and a pure-Python fallback.

Inputs are *normalised* texts (lowercase, single-space separated words; see data.norm_text).
`overlap_flags(test, train, n)[i]` is True iff train[i] shares at least one word n-gram with any test text.

Build the accelerator with `scripts/build_native.sh`; override the library path with QWEN4LAB_NATIVE_LIB.
The native path compares 64-bit n-gram hashes: a collision can only cause a spurious "overlap"
(a train row dropped needlessly), never a missed leak.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional, Sequence

_LIB: Optional[ctypes.CDLL] = None
_TRIED = False
_DEFAULT = Path(__file__).parent / "_native" / "libngram_overlap.so"


def _load() -> Optional[ctypes.CDLL]:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    path = Path(os.environ.get("QWEN4LAB_NATIVE_LIB", _DEFAULT))
    if not path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(path))
        lib.qwen4lab_native_abi_version.restype = ctypes.c_int
        if lib.qwen4lab_native_abi_version() != 1:
            return None
        lib.ngram_overlap_flags.restype = ctypes.c_int
        lib.ngram_overlap_flags.argtypes = [
            ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t,
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8)]
        _LIB = lib
    except OSError:
        _LIB = None
    return _LIB


def native_available() -> bool:
    return _load() is not None


def _c_array(texts: Sequence[str]):
    arr = (ctypes.c_char_p * len(texts))()
    arr[:] = [t.encode("utf-8") for t in texts]
    return arr


def overlap_flags_native(test: Sequence[str], train: Sequence[str], n: int, threads: int = 0) -> list[bool]:
    lib = _load()
    if lib is None:
        raise RuntimeError("native library not built; run scripts/build_native.sh")
    out = (ctypes.c_uint8 * len(train))()
    rc = lib.ngram_overlap_flags(_c_array(test), len(test), _c_array(train), len(train), n, threads, out)
    if rc != 0:
        raise ValueError("ngram_overlap_flags rejected its arguments")
    return [bool(x) for x in out]


def overlap_flags_python(test: Sequence[str], train: Sequence[str], n: int) -> list[bool]:
    def grams(text: str) -> set:
        w = text.split()
        return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}

    test_grams: set = set()
    for t in test:
        test_grams |= grams(t)
    return [bool(grams(t) & test_grams) for t in train]


def overlap_flags(test: Sequence[str], train: Sequence[str], n: int, prefer_native: bool = True,
                  threads: int = 0) -> list[bool]:
    if n <= 0:
        raise ValueError("n must be positive")
    if prefer_native and native_available():
        return overlap_flags_native(test, train, n, threads)
    return overlap_flags_python(test, train, n)
