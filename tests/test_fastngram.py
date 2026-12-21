import random

import pytest

from qwen4lab import fastngram
from qwen4lab.data import decontaminate, make_example

native = pytest.mark.skipif(not fastngram.native_available(),
                            reason="native library not built (scripts/build_native.sh)")


def test_python_fallback_basic():
    test = ["a b c d e f"]
    assert fastngram.overlap_flags_python(test, ["x a b c d y", "a b c", "f e d c b a"], 4) == [True, False, False]


def test_invalid_n():
    with pytest.raises(ValueError):
        fastngram.overlap_flags(["a"], ["a"], 0)


def test_prefer_native_false_never_needs_library():
    assert fastngram.overlap_flags(["a b c"], ["a b c"], 3, prefer_native=False) == [True]


@native
def test_native_matches_python_on_random_text():
    rng = random.Random(0)
    vocab = [f"w{i}" for i in range(40)]            # small vocab -> many genuine overlaps
    gen = lambda: " ".join(rng.choice(vocab) for _ in range(rng.randint(0, 30)))
    for n in (1, 2, 3, 5, 13):
        test = [gen() for _ in range(60)]
        train = [gen() for _ in range(300)]
        assert fastngram.overlap_flags_native(test, train, n) == fastngram.overlap_flags_python(test, train, n), n


@native
def test_native_edge_cases():
    f = fastngram.overlap_flags_native
    assert f([], ["a b c"], 2) == [False]
    assert f(["a b c"], [], 2) == []
    assert f(["a b"], ["a b"], 3) == [False]        # shorter than n -> no n-grams
    assert f(["a b c"], ["", "   "], 2) == [False, False]
    assert f(["a b c"], ["c b a"], 2) == [False]    # order matters


@native
def test_native_threaded_path_agrees_with_single_thread():
    rng = random.Random(1)
    vocab = [f"w{i}" for i in range(30)]
    gen = lambda: " ".join(rng.choice(vocab) for _ in range(20))
    test, train = [gen() for _ in range(20)], [gen() for _ in range(5000)]   # > 2048 rows -> threads
    assert fastngram.overlap_flags_native(test, train, 6, threads=4) == fastngram.overlap_flags_native(test, train, 6, threads=1)


@native
def test_unicode_survives_encoding():
    assert fastngram.overlap_flags_native(["数学 题目 一 二 三"], ["这是 数学 题目 一 二 三 吗"], 5) == [True]


def _row(i, text):
    return make_example(id=f"r{i}", source="s", category="c", difficulty="d", kind="math", problem=text, answer="1")


@native
def test_decontaminate_native_equals_python_path():
    long = "A train leaves the station at noon traveling east at sixty miles per hour while another leaves later"
    tests = {"t": [_row(0, long), _row(1, "Short exact problem")]}
    train = [_row(10, "Short exact problem"), _row(11, "Q: " + long + " done"), _row(12, "Totally different words here " * 5)]
    a = decontaminate(train, tests, 13, prefer_native=True)
    b = decontaminate(train, tests, 13, prefer_native=False)
    assert [r["id"] for r in a[0]] == [r["id"] for r in b[0]] == ["r12"] and a[1] == b[1] == 2
