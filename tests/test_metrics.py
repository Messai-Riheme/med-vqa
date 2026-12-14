import pytest

from medvqa.evaluation.metrics import (
    bleu,
    compute_metrics,
    confusion_matrix,
    exact_match,
    format_report,
    meteor,
    rouge_l,
    token_prf,
)


def test_exact_match_is_normalised():
    assert exact_match("Yes.", "yes") == 1.0
    assert exact_match("the left lung", "left lung") == 1.0
    assert exact_match("no", "yes") == 0.0


def test_token_prf_values():
    p, r, f = token_prf("left lung opacity", "left lung")
    assert (p, r) == (pytest.approx(2 / 3), 1.0)
    assert f == pytest.approx(0.8)
    assert token_prf("", "") == (1.0, 1.0, 1.0)
    assert token_prf("lung", "") == (0.0, 0.0, 0.0)
    assert token_prf("x", "y") == (0.0, 0.0, 0.0)


def test_rouge_l_known_value():
    # LCS("x b c d", "x c d e") = 3 -> P = R = 3/4 -> F = 0.75
    assert rouge_l("x b c d", "x c d e") == pytest.approx(0.75)
    assert rouge_l("the lung", "lung") == 1.0  # articles are normalised away
    assert rouge_l("x", "y") == 0.0
    assert rouge_l("same words", "same words") == 1.0


def test_bleu_behaviour():
    assert bleu("left lung", "left lung", 1) == pytest.approx(1.0)
    assert bleu("left lung", "left lung", 4) > 0.0  # smoothing keeps short exact answers > 0
    assert bleu("kidney", "lung", 1) < 0.01
    assert 0.0 < bleu("the left lung base", "left lung", 1) < 1.0


def test_meteor_is_none_or_probability():
    value = meteor("left lung", "left lung")
    assert value is None or 0.0 <= value <= 1.0


def test_confusion_matrix_counts():
    cm = confusion_matrix(["Yes", "no", "maybe", "yes"], ["yes", "yes", "no", "no"])
    assert cm["labels"] == ["yes", "no", "other"]
    assert cm["matrix"] == [[1, 1, 0], [1, 0, 1], [0, 0, 0]]


def test_compute_metrics_splits_open_closed():
    preds = ["yes", "no", "lung", "heart"]
    golds = ["yes", "yes", "lung", "liver"]
    types = ["CLOSED", "CLOSED", "OPEN", "OPEN"]
    m = compute_metrics(preds, golds, types)
    assert m["overall"]["count"] == 4 and m["overall"]["exact_match"] == pytest.approx(0.5)
    assert m["closed"]["exact_match"] == pytest.approx(0.5)
    assert m["open"]["exact_match"] == pytest.approx(0.5)
    assert m["closed_confusion_matrix"]["matrix"][0] == [1, 1, 0]
    assert "exact_match" in format_report(m)


def test_empty_subset_and_length_check():
    m = compute_metrics(["lung"], ["lung"], ["OPEN"])
    assert m["closed"] == {"count": 0} and m["closed_confusion_matrix"] is None
    assert "n/a" in format_report(m)
    with pytest.raises(ValueError):
        compute_metrics(["a"], ["a", "b"], ["OPEN"])
