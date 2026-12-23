"""Rule-based verifiers (no LLM judge): symbolic math equivalence and multiple choice."""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional

from .answers import extract_choice, last_boxed, normalize_choice

try:  # pip install math-verify
    from math_verify import parse as _mv_parse
    from math_verify import verify as _mv_verify

    HAVE_MATH_VERIFY = True
except Exception:  # pragma: no cover - exercised only when the package is missing
    HAVE_MATH_VERIFY = False


_STRIP_TOKENS = [r"\left", r"\right", r"\!", r"\,", r"\;", r"\:", r"\ ", r"\$", "$", "^\\circ", "^{\\circ}", r"\%", "%"]


def normalize_math_string(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\(?:text|textbf|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    for t in _STRIP_TOKENS:
        s = s.replace(t, "")
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".")


def _to_fraction(s: str) -> Optional[Fraction]:
    s = s.replace(",", "")
    m = re.fullmatch(r"(-?)\\frac\{(\d+)\}\{(\d+)\}", s)
    if m:
        den = int(m.group(3))
        if den == 0:
            return None
        return Fraction(int(m.group(2)), den) * (-1 if m.group(1) else 1)
    try:
        return Fraction(s)  # handles '3/4', '0.5', '-7'
    except (ValueError, ZeroDivisionError):
        return None


def _fallback_equal(pred: str, gold: str) -> bool:
    p, g = normalize_math_string(pred), normalize_math_string(gold)
    if p == g:
        return True
    pf, gf = _to_fraction(p), _to_fraction(g)
    return pf is not None and gf is not None and pf == gf


_PLAIN_DECIMAL = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?")
_PLAIN_FRACTION = re.compile(r"(-?)(?:\\frac\{(\d+)\}\{(\d+)\}|(\d+)/(\d+))")
_BASE_SUBSCRIPT = re.compile(r"(.+?)_\{?(\d+)\}?")


def plain_number(s: str) -> Optional[Fraction]:
    """The exact value of a plain numeral ('-12', '1,234', '.5', '18.0', '3/4', '\\frac{3}{4}', '$18', '50\\%'),
    else None. Commas count only as thousands separators, so '1,2' (a pair) is not the number 12."""
    s = normalize_math_string(s)
    if _PLAIN_DECIMAL.fullmatch(s) and any(c.isdigit() for c in s):
        return Fraction(s.replace(",", ""))
    m = _PLAIN_FRACTION.fullmatch(s)
    if m:
        num, den = (m.group(2), m.group(3)) if m.group(2) is not None else (m.group(4), m.group(5))
        if int(den) == 0:
            return None
        return Fraction(int(num), int(den)) * (-1 if m.group(1) else 1)
    return None


def verify_math(final_text: str, gold: str) -> bool:
    """True iff the LAST \\boxed{} in `final_text` is mathematically equal to `gold`.

    Only the boxed content is graded, so a stray number elsewhere never earns credit. Two plain numerals are
    compared exactly: math-verify rounds to 6 decimal places, which accepted .0000673 for .0000672 (a "close"
    answer earns nothing here). An answer in a different base (52_9 for 52_8) is wrong.
    """
    boxed = last_boxed(final_text)
    if boxed is None or not boxed.strip():
        return False
    p_num, g_num = plain_number(boxed), plain_number(gold)
    if p_num is not None and g_num is not None:
        return p_num == g_num
    p_base = _BASE_SUBSCRIPT.fullmatch(normalize_math_string(boxed))
    g_base = _BASE_SUBSCRIPT.fullmatch(normalize_math_string(gold))
    if p_base and g_base and p_base.group(2) != g_base.group(2):
        return False
    if HAVE_MATH_VERIFY:
        try:
            g = _mv_parse(f"${gold}$")
            p = _mv_parse(f"\\boxed{{{boxed}}}")
            if g and p:
                return bool(_mv_verify(g, p))
        except Exception:
            pass  # fall through to the string/number comparison
    return _fallback_equal(boxed, gold)


def verify_choice(final_text: str, gold_letter: str) -> bool:
    pred = extract_choice(final_text)
    gold = normalize_choice(gold_letter)
    return pred is not None and gold is not None and pred == gold


def verify(final_text: str, gold: str, kind: str = "math") -> bool:
    if kind == "choice":
        return verify_choice(final_text, gold)
    if kind == "math":
        return verify_math(final_text, gold)
    raise ValueError(f"unknown answer kind: {kind!r}")


def format_ok(final_text: str, kind: str = "math") -> bool:
    """A well-formed final answer: a non-empty \\boxed{}; for choices, a clean letter."""
    boxed = last_boxed(final_text)
    if boxed is None or not boxed.strip():
        return False
    if kind == "choice":
        return normalize_choice(boxed) is not None
    return True
