"""Answer extraction and comparison for GSM8K / MATH.

Deliberately dependency-free and conservative: a lightweight normalizer plus
numeric comparison. Good enough for relative comparisons between interventions;
swap in ``math-verify`` later if we need symbolic equivalence.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional


def last_boxed(text: str) -> Optional[str]:
    """Return the contents of the last ``\\boxed{...}`` (or ``\\fbox{...}``), handling nested braces."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        # "\boxed 5" form
        m = re.match(r"\\boxed\s+([^\s$]+)", text[idx:])
        return m.group(1) if m else None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None


_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")


def extract_answer(completion: str) -> Optional[str]:
    """Prefer \\boxed{}, then a GSM8K-style '####', then the last number in the text."""
    boxed = last_boxed(completion)
    if boxed is not None:
        return boxed.strip()
    if "####" in completion:
        return completion.split("####")[-1].strip().split("\n")[0]
    nums = _NUM_RE.findall(completion)
    return nums[-1] if nums else None


def normalize(ans: str) -> str:
    s = ans.strip()
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(mathrm|textbf|mathbf)\{([^}]*)\}", r"\2", s)
    for tok in ["\\left", "\\right", "\\!", "\\,", "\\;", "\\ ", "\\$", "$", "^\\circ", "^{\\circ}", "\\%", "%"]:
        s = s.replace(tok, "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"^(x|y|a|b|n|k)\s*=\s*", "", s)  # "x = 5" -> "5"
    s = re.sub(r"\s*(dollars?|cents?|units?|degrees?|cm|m|km|inches|feet|meters|hours?|minutes?)\s*$", "", s)
    s = s.replace(" ", "").rstrip(".")
    if re.fullmatch(r"-?[\d,]+(\.\d+)?", s):
        s = s.replace(",", "")
    return s


def _to_number(s: str) -> Optional[Fraction]:
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m:
        try:
            val = Fraction(int(m.group(2)), int(m.group(3)))
            return -val if m.group(1) else val
        except ZeroDivisionError:
            return None
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m and int(m.group(2)) != 0:
        return Fraction(int(m.group(1)), int(m.group(2)))
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def is_correct(predicted: Optional[str], gold: str) -> bool:
    if predicted is None:
        return False
    p, g = normalize(predicted), normalize(gold)
    if p == g:
        return True
    pn, gn = _to_number(p), _to_number(g)
    if pn is not None and gn is not None:
        # Exact rational arithmetic: a degenerate completion can emit a number too large for float().
        return abs(pn - gn) <= Fraction(1, 10**6) * max(Fraction(1), abs(gn))
    return _symbolic_equal(predicted, gold)


def _symbolic_equal(predicted: str, gold: str) -> bool:
    """Symbolic equivalence via math-verify when it is installed (same check the steering code uses)."""
    try:
        from math_verify import parse, verify
    except ImportError:
        return False
    try:
        return bool(verify(parse(f"${gold}$"), parse(f"${predicted}$")))
    except Exception:
        return False
