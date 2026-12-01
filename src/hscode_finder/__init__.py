"""hscode-finder: a small, open model that suggests HS / HSN codes for products."""

from .codes import format_code, leading_digits_correct, match_at, normalize, truncate
from .metrics import Report, evaluate

__all__ = [
    "Report",
    "evaluate",
    "format_code",
    "leading_digits_correct",
    "match_at",
    "normalize",
    "truncate",
]

__version__ = "0.0.1"
