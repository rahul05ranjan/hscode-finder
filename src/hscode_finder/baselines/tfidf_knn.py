"""Baseline 0: nearest neighbour over past rulings, by shared words.

Find the training rulings whose descriptions share the most words with the
new product (TF-IDF + cosine similarity) and vote on their codes. No neural
network, runs in seconds on a laptop. Every real model in this project must
beat this number, or it isn't worth shipping.
"""

from __future__ import annotations

from typing import Sequence

from ..data import Example
from ._vote import vote


class TfidfKnn:
    def __init__(self, k: int = 25, level: int = 10):
        self.k = k
        self.level = level  # how many digits of the neighbours' codes to vote on

    def fit(self, examples: Sequence[Example]) -> "TfidfKnn":
        from sklearn.feature_extraction.text import TfidfVectorizer

        if not examples:
            raise ValueError("no training examples")
        self._codes = [e.code[: self.level] for e in examples]
        self._vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        self._matrix = self._vec.fit_transform([e.text for e in examples])
        return self

    def predict(self, texts: Sequence[str], top_n: int = 10) -> list[list[str]]:
        """Ranked candidate codes for each text, best first."""
        q = self._vec.transform(list(texts))
        sims = (q @ self._matrix.T).toarray()
        return vote(sims, self._codes, self.k, top_n)
