"""Helpers for working with Harmonized System (HS) / HTS / HSN codes.

Codes appear in many shapes in the wild: "7307.19.9060", "7307199060",
"0101.21", 101210000 (an integer that lost its leading zero), "HSN 61091000".
Everything in this project works on a plain string of digits, so these helpers
turn any of those shapes into digits and compare codes level by level.

Levels of the code:
    2 digits  = chapter        (e.g. 61   knitted apparel)
    4 digits  = heading        (e.g. 6109 T-shirts, singlets)
    6 digits  = subheading     (e.g. 610910 of cotton)  <- same in every country
    8 digits  = national line  (India HSN / tariff item, EU CN)
    10 digits = national stat  (US HTS statistical suffix)
"""

from __future__ import annotations

import re

LEVELS = (2, 4, 6, 8, 10)

_NON_DIGIT = re.compile(r"\D")


def normalize(code: str | int, width: int | None = None) -> str:
    """Return the digits of ``code`` as a string.

    ``width`` left-pads with zeros. Use it when a source stores codes as
    integers, which drops the leading zero of chapters 01-09
    (e.g. 101210000 -> "0101210000" with width=10).
    """
    if code is None:
        raise ValueError("code is None")
    digits = _NON_DIGIT.sub("", str(code))
    if not digits:
        raise ValueError(f"no digits in code {code!r}")
    if width is not None:
        if len(digits) > width:
            raise ValueError(f"code {code!r} has more than {width} digits")
        digits = digits.zfill(width)
    return digits


def truncate(code: str | int, level: int) -> str:
    """First ``level`` digits of a code, e.g. truncate("7307.19.9060", 6) -> "730719"."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level}")
    digits = normalize(code)
    if len(digits) < level:
        raise ValueError(f"code {code!r} is shorter than {level} digits")
    return digits[:level]


def format_code(code: str | int) -> str:
    """Pretty-print digits the usual way: 7307199060 -> "7307.19.90.60"."""
    d = normalize(code)
    parts = [d[:4]] + [d[i : i + 2] for i in range(4, len(d), 2)]
    return ".".join(p for p in parts if p)


def leading_digits_correct(pred: str | int, gold: str | int, max_digits: int = 10) -> int:
    """How many digits match from the start, stopping at the first mismatch.

    This is the "average digits correct" measure used by the ATLAS paper: a
    prediction that gets the chapter and heading right but the subheading
    wrong scores 4.
    """
    p, g = normalize(pred), normalize(gold)
    n = 0
    for a, b in zip(p[:max_digits], g[:max_digits]):
        if a != b:
            break
        n += 1
    return n


def match_at(pred: str | int, gold: str | int, level: int) -> bool:
    """True if the first ``level`` digits agree (and both codes are that long)."""
    p, g = normalize(pred), normalize(gold)
    if len(p) < level or len(g) < level:
        return False
    return p[:level] == g[:level]
