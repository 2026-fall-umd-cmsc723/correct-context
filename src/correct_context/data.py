"""Benchmark loaders. Each returns a list of :class:`Problem` with a uniform schema."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from datasets import load_dataset


@dataclass
class Problem:
    id: str
    question: str
    answer: str  # canonical final answer (string)
    source: str
    level: Optional[str] = None
    subject: Optional[str] = None


def _gsm8k(split: str) -> List[Problem]:
    ds = load_dataset("openai/gsm8k", "main", split=split)
    out = []
    for i, row in enumerate(ds):
        final = row["answer"].split("####")[-1].strip().replace(",", "")
        out.append(Problem(f"gsm8k-{split}-{i}", row["question"], final, "gsm8k"))
    return out


def _math500(split: str) -> List[Problem]:
    if split != "test":
        raise ValueError("MATH-500 only has a test split; use 'math' with split=train for development data.")
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [
        Problem(row["unique_id"], row["problem"], row["answer"], "math500", str(row["level"]), row["subject"])
        for row in ds
    ]


def _math(split: str) -> List[Problem]:
    # Full Hendrycks MATH (7.5k train / 5k test). Train split is for building steering/probe data.
    from .grading import last_boxed

    configs = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
               "number_theory", "prealgebra", "precalculus"]
    out = []
    for cfg in configs:
        ds = load_dataset("EleutherAI/hendrycks_math", cfg, split=split)
        for i, row in enumerate(ds):
            ans = last_boxed(row["solution"]) or ""
            out.append(Problem(f"math-{split}-{cfg}-{i}", row["problem"], ans, "math", row["level"], cfg))
    return out


DATASETS: Dict[str, Callable[[str], List[Problem]]] = {
    "gsm8k": _gsm8k,
    "math500": _math500,
    "math": _math,
}


def load_problems(name: str, split: str = "test", n: Optional[int] = None, seed: int = 0) -> List[Problem]:
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Known: {sorted(DATASETS)}")
    problems = DATASETS[name](split)
    if n is not None and n < len(problems):
        problems = random.Random(seed).sample(problems, n)
    return problems
