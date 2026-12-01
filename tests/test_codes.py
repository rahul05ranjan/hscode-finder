import pytest

from hscode_finder.codes import format_code, leading_digits_correct, match_at, normalize, truncate


def test_normalize_strips_punctuation():
    assert normalize("7307.19.9060") == "7307199060"
    assert normalize("HSN 6109 10 00") == "61091000"


def test_normalize_pads_integer_codes():
    # HSCodeComp stores codes as ints, dropping chapter 01's leading zero
    assert normalize(101210000, width=10) == "0101210000"


def test_normalize_rejects_bad_input():
    with pytest.raises(ValueError):
        normalize("no digits")
    with pytest.raises(ValueError):
        normalize("12345678901", width=10)


def test_truncate_levels():
    assert truncate("7307.19.9060", 2) == "73"
    assert truncate("7307.19.9060", 6) == "730719"
    with pytest.raises(ValueError):
        truncate("7307", 6)
    with pytest.raises(ValueError):
        truncate("7307199060", 5)


def test_format_code():
    assert format_code("7307199060") == "7307.19.90.60"
    assert format_code("610910") == "6109.10"


def test_leading_digits_correct():
    assert leading_digits_correct("7307199060", "7307199060") == 10
    assert leading_digits_correct("7307919000", "7307199060") == 4
    assert leading_digits_correct("8471", "7307199060") == 0


def test_match_at():
    assert match_at("7307.19.1234", "7307.19.9060", 6)
    assert not match_at("7307.19.1234", "7307.19.9060", 10)
    assert not match_at("7307", "7307.19.9060", 6)  # too short to judge
