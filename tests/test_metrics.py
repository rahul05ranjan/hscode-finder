import pytest

from hscode_finder.metrics import evaluate


def test_perfect_predictions():
    rep = evaluate([["7307199060"], ["6109100012"]], ["7307199060", "6109100012"])
    assert rep.accuracy == {2: 1.0, 4: 1.0, 6: 1.0, 10: 1.0}
    assert rep.avg_digits_correct == 10
    assert rep.topk_6digit[1] == 1.0


def test_partial_and_topk():
    preds = [
        ["7307919000", "7307199060"],  # heading right, subheading wrong; right answer 2nd
        [],  # no prediction counts as wrong
    ]
    rep = evaluate(preds, ["7307199060", "6109100012"])
    assert rep.accuracy[4] == 0.5
    assert rep.accuracy[6] == 0.0
    assert rep.avg_digits_correct == 2.0  # (4 + 0) / 2
    assert rep.topk_6digit[1] == 0.0
    assert rep.topk_6digit[3] == 0.5


def test_length_mismatch():
    with pytest.raises(ValueError):
        evaluate([["1"]], [])


def test_report_formats():
    rep = evaluate([["7307199060"]], ["7307199060"])
    assert "6-digit exact" in rep.to_markdown()
    assert rep.as_dict()["accuracy"]["6-digit"] == 1.0
