"""Regression checks for the offline challenger experiment."""
import numpy as np
import pytest

from scripts.evaluate_challenger import measure, operating_point


def test_cap_respects_tied_scores():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([.3, .7, .7, .7, .9])
    assert operating_point(y, p, 0) == .9
    assert operating_point(y, p, .5) == .7


def test_binary_and_display_rates_are_distinct():
    row = measure([0, 0, 0, 1], [.55, .6, .8, .85], .57)
    assert row["fp"] == 2
    assert row["human_machine_label"] == pytest.approx(1 / 3)
    assert row["accuracy"] == .5
    assert row["recall"] == 1


def test_no_feasible_positive_decision():
    with pytest.raises(ValueError):
        operating_point([0, 1], [.9, .2], 0)
    with pytest.raises(ValueError):
        operating_point([1, 1], [.8, .9], .1)


def test_wider_band_matches_predictor_boundary():
    from ml.inference import presentation_label

    scores = np.array([.39, .4, .6, .67, .68, .98])
    row = measure([0, 0, 0, 0, 0, 1], scores, .57, .67)
    labels = [presentation_label(p, True, (.4, .67)) for p in scores]
    assert row["mixed_fraction"] == labels.count("mixed") / len(scores)
    assert row["human_machine_label"] == .2
    assert row["machine_label_recall"] == 1
