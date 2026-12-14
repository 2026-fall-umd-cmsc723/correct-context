"""Cheap, text-level collapse-mode indicators (rambling, loops, truncation)."""

from __future__ import annotations

from typing import Dict, List


def repetition_rate(token_ids: List[int], n: int = 4) -> float:
    """Fraction of n-grams that are repeats. ~0 for normal text, high for loops."""
    if len(token_ids) < n + 1:
        return 0.0
    grams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def collapse_metrics(token_ids: List[int], finish_reason: str, has_answer: bool) -> Dict[str, float]:
    rep = repetition_rate(token_ids)
    return {
        "rep4": rep,
        "truncated": float(finish_reason == "length"),
        "no_answer": float(not has_answer),
        # Heuristic loop flag; tune once we look at real traces.
        "looping": float(rep > 0.3 and finish_reason == "length"),
    }


# --- Loop detectors ported from the steering code (kv-cache-manipulation) so both halves of the
# --- project report the same quantities.
def end_loop(token_ids: List[int]) -> bool:
    """The output ends with three consecutive copies of some token sequence (length >= 2)."""
    for size in range(2, len(token_ids) // 3 + 1):
        if token_ids[-size:] == token_ids[-2 * size:-size] == token_ids[-3 * size:-2 * size]:
            return True
    return False


def repeated_32gram(token_ids: List[int]) -> bool:
    """Some 32-token n-gram occurs at least three times anywhere in the output."""
    counts: Dict[tuple, int] = {}
    for i in range(len(token_ids) - 31):
        gram = tuple(token_ids[i:i + 32])
        counts[gram] = counts.get(gram, 0) + 1
        if counts[gram] >= 3:
            return True
    return False
