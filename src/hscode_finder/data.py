"""Loaders for the public HS code datasets used in this project.

Each loader returns a list of ``Example(text, code, source)`` with ``code`` as a
plain digit string, so every model and baseline sees the same shape.

Datasets
--------
CROSS rulings (Flexify.AI, Apache-2.0, attribution required):
    https://huggingface.co/datasets/Dayanand314Krishna/cross_rulings_hts_dataset_for_tariffs
    ~18.3k train / 200 validation / 200 test US customs rulings. Each row is a
    chat: the user asks for the HTS code of a product, the assistant answers
    "HTS US Code -> 7307.19.9060" followed by reasoning.

HSCodeComp (Alibaba AIDC, Apache-2.0):
    https://huggingface.co/datasets/ATH-MaaS/HSCodeComp
    632 noisy e-commerce listings with 10-digit HS codes. Codes are stored as
    integers, so chapters 01-09 lose their leading zero; we pad to 10 digits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from .codes import normalize

CROSS_REPO = "Dayanand314Krishna/cross_rulings_hts_dataset_for_tariffs"
HSCODECOMP_REPO = "ATH-MaaS/HSCodeComp"

_CODE_IN_ANSWER = re.compile(r"HTS\s*US\s*Code\s*-?>\s*([0-9][0-9.\s]*[0-9])", re.IGNORECASE)
_QUESTION_PREFIX = re.compile(r"^\s*What is the HTS US Code for\s*", re.IGNORECASE)


@dataclass(frozen=True)
class Example:
    text: str
    code: str
    source: str


def parse_cross_messages(messages: list[dict]) -> Example | None:
    """Turn one CROSS chat row into an Example. Returns None if it can't be parsed."""
    user = next((m["content"] for m in messages if m.get("role") == "user"), None)
    answer = next((m["content"] for m in messages if m.get("role") == "assistant"), None)
    if not user or not answer:
        return None
    m = _CODE_IN_ANSWER.search(answer)
    if not m:
        return None
    try:
        code = normalize(m.group(1))
    except ValueError:
        return None
    text = _QUESTION_PREFIX.sub("", user).strip().rstrip("?").strip()
    if not text:
        return None
    return Example(text=text, code=code, source="cross")


def parse_hscodecomp_row(row: dict) -> Example | None:
    """Turn one HSCodeComp row into an Example (product name + attributes + category path)."""
    name = (row.get("product_name") or "").strip()
    if not name or row.get("hs_code") is None:
        return None
    parts = [name]
    attrs = (row.get("product_attributes") or "").strip()
    if attrs:
        parts.append(attrs)
    cats = [row.get(f"cate_lv{i}_desc") for i in range(1, 6)]
    cats = [c.strip() for c in cats if c and c.strip()]
    if cats:
        parts.append("Category: " + " > ".join(cats))
    return Example(text="\n".join(parts), code=normalize(row["hs_code"], width=10), source="hscodecomp")


def _load_hf(repo: str, split: str):
    try:
        from datasets import load_dataset
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install 'hscode-finder[data]' to download datasets") from e
    return load_dataset(repo, split=split)


def load_cross(split: str = "train") -> list[Example]:
    """CROSS rulings split ('train', 'validation' or 'test')."""
    rows = _load_hf(CROSS_REPO, split)
    return [ex for ex in (parse_cross_messages(r["messages"]) for r in rows) if ex]


def load_hscodecomp() -> list[Example]:
    """All 632 HSCodeComp listings (test only; never train on these)."""
    rows = _load_hf(HSCODECOMP_REPO, "test")
    return [ex for ex in (parse_hscodecomp_row(r) for r in rows) if ex]


def _norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def remove_overlap(train: Iterable[Example], held_out: Iterable[Example]) -> list[Example]:
    """Drop training examples whose normalized text also appears in a held-out set.

    CROSS has near-identical rulings for the same product; leaving them in
    training inflates test scores. This exact-match pass is the first check;
    the plan adds a near-duplicate (embedding similarity) pass on top.
    """
    banned = {_norm_text(e.text) for e in held_out}
    return [e for e in train if _norm_text(e.text) not in banned]
