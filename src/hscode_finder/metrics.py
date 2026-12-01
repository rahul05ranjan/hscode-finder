"""Scoring for HS code predictions.

Reports the numbers that public benchmarks use, so results can be compared
directly with published tables:

* exact accuracy at 2 / 4 / 6 / 10 digits (ATLAS / CROSS benchmark)
* average leading digits correct (ATLAS)
* top-k accuracy at 6 digits (how often the right subheading is in the
  shortlist a person would review)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .codes import LEVELS, leading_digits_correct, match_at


@dataclass
class Report:
    n: int
    accuracy: dict[int, float] = field(default_factory=dict)  # level -> share correct
    avg_digits_correct: float = 0.0
    topk_6digit: dict[int, float] = field(default_factory=dict)  # k -> share correct

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "accuracy": {f"{lvl}-digit": round(v, 4) for lvl, v in self.accuracy.items()},
            "avg_digits_correct": round(self.avg_digits_correct, 3),
            "top_k_6digit": {f"top-{k}": round(v, 4) for k, v in self.topk_6digit.items()},
        }

    def to_markdown(self) -> str:
        rows = ["| Measure | Score |", "| --- | --- |"]
        for lvl, v in self.accuracy.items():
            rows.append(f"| {lvl}-digit exact | {v:.1%} |")
        rows.append(f"| Avg. leading digits correct | {self.avg_digits_correct:.2f} |")
        for k, v in self.topk_6digit.items():
            rows.append(f"| 6-digit in top-{k} | {v:.1%} |")
        rows.append(f"| Examples | {self.n} |")
        return "\n".join(rows)


def evaluate(
    ranked_predictions: Sequence[Sequence[str]],
    golds: Sequence[str],
    levels: Sequence[int] = (2, 4, 6, 10),
    ks: Sequence[int] = (1, 3, 5, 10),
    max_digits: int = 10,
) -> Report:
    """Score ranked predictions against gold codes.

    ``ranked_predictions[i]`` is the model's list of codes for example ``i``,
    best first. Only the first entry counts for exact accuracy; the whole list
    counts for top-k. An empty list counts as wrong everywhere.
    """
    if len(ranked_predictions) != len(golds):
        raise ValueError("predictions and golds must have the same length")
    for lvl in levels:
        if lvl not in LEVELS:
            raise ValueError(f"unknown level {lvl}")
    n = len(golds)
    if n == 0:
        raise ValueError("nothing to evaluate")

    hits = {lvl: 0 for lvl in levels}
    digits = 0
    topk_hits = {k: 0 for k in ks}

    for preds, gold in zip(ranked_predictions, golds):
        if not preds:
            continue
        top = preds[0]
        for lvl in levels:
            hits[lvl] += match_at(top, gold, lvl)
        digits += leading_digits_correct(top, gold, max_digits=max_digits)
        for k in ks:
            if any(match_at(p, gold, 6) for p in preds[:k]):
                topk_hits[k] += 1

    return Report(
        n=n,
        accuracy={lvl: hits[lvl] / n for lvl in levels},
        avg_digits_correct=digits / n,
        topk_6digit={k: topk_hits[k] / n for k in ks},
    )
