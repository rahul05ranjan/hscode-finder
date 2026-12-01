"""Baseline 1: nearest neighbour over past rulings, by meaning.

Same voting as the TF-IDF baseline, but similarity comes from an
off-the-shelf sentence-embedding model (no fine-tuning). This shows how much
a general "understands meaning" model helps before we train anything, and is
the starting point the fine-tuned retriever has to beat.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from ..data import Example
from ._vote import vote

Encoder = Callable[[Sequence[str]], np.ndarray]

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def sentence_transformer_encoder(model_name: str = DEFAULT_MODEL, batch_size: int = 64) -> Encoder:
    """Wrap a sentence-transformers model as an encoder returning unit-length vectors."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install 'hscode-finder[train]' for embedding baselines") from e
    model = SentenceTransformer(model_name)

    def encode(texts: Sequence[str]) -> np.ndarray:
        return model.encode(
            list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 1000
        )

    return encode


class EmbeddingKnn:
    def __init__(self, encoder: Encoder, k: int = 25, level: int = 10):
        self.encoder = encoder
        self.k = k
        self.level = level

    def fit(self, examples: Sequence[Example]) -> "EmbeddingKnn":
        if not examples:
            raise ValueError("no training examples")
        self._codes = [e.code[: self.level] for e in examples]
        self._matrix = _unit(np.asarray(self.encoder([e.text for e in examples]), dtype=np.float32))
        return self

    def predict(self, texts: Sequence[str], top_n: int = 10) -> list[list[str]]:
        q = _unit(np.asarray(self.encoder(list(texts)), dtype=np.float32))
        return vote(q @ self._matrix.T, self._codes, self.k, top_n)


def _unit(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)
