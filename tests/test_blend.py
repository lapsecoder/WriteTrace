"""Regression tests for the recall-constrained detector."""
import numpy as np
import pytest

from scripts.evaluate_blend import choose, cutoff, passes


def test_cutoff_preserves_recall_with_tied_scores():
    scores = np.array([.2, .55, .55, .8])
    assert cutoff(scores, 2, .7) == .55
    boundary = cutoff(scores, 2, .7, strict=True)
    assert (scores > boundary).sum() == 3
    assert cutoff(scores, 1, .6) == .6
    with pytest.raises(ValueError):
        cutoff(scores, 5, .7)


def test_both_recall_targets_and_caps():
    y = np.array([0, 1, 1, 1, 1])
    live = np.array([.99, .1, .51, .61, .9])
    previous = np.array([.99, .1, .3, .7, .9])
    scores = np.array([.1, .1, .52, .63, .99])
    threshold, high = choose(y, live, previous, scores,
                             {"threshold": .57, "mixed_high": .67})
    assert threshold == .52
    assert high < .63
    assert (scores[y == 1] > high).sum() == 2


def test_less_recall_or_accuracy_cannot_be_hidden_by_fewer_flags():
    old = dict(fpr=.1, accuracy=.89, recall=.88,
               machine_label_recall=.8, human_machine_label=.08)
    new = dict(old, fpr=.08, human_machine_label=.06)
    assert passes(new, old)
    for metric in ("recall", "accuracy", "machine_label_recall"):
        assert not passes({**new, metric: old[metric] - .001}, old)


def test_domain_weights_do_not_use_evaluation_counts():
    import pandas as pd
    from scripts.evaluate_blend import domain_weights

    train = pd.DataFrame({"domain": ["a"] * 4 + ["b"] * 2,
                          "label": [1, 0, 0, 0, 0, 1]})
    weights = domain_weights(train)
    assert weights.mean() == pytest.approx(1)
    assert weights[0] / weights[1] == pytest.approx(np.sqrt(3))
    assert weights[4] == weights[5]
