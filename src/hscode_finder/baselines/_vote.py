"""Shared nearest-neighbour voting used by the kNN baselines."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np


def vote(sims: np.ndarray, codes: Sequence[str], k: int, top_n: int) -> list[list[str]]:
    """Turn a (queries x train) similarity matrix into ranked code lists.

    For each query, the ``k`` most similar training examples vote for their
    code, weighted by similarity. Neighbours with similarity <= 0 don't vote.
    """
    out: list[list[str]] = []
    for row in np.asarray(sims):
        k_eff = min(k, row.shape[0])
        idx = np.argpartition(-row, k_eff - 1)[:k_eff]
        idx = idx[np.argsort(-row[idx])]
        scores: dict[str, float] = defaultdict(float)
        for i in idx:
            if row[i] > 0:
                scores[codes[i]] += float(row[i])
        out.append(sorted(scores, key=scores.get, reverse=True)[:top_n])
    return out
