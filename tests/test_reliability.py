import numpy as np
import pytest

from ml.inference import repeated_passages, presentation_label
from scripts.reliability import counts, LABELS


def test_bins_match_live_decisions_on_boundaries():
    p = np.array([0, .19999999, .2, .399999, .4, .5, .6, .600001, .8, .800001, 1])
    y = np.arange(len(p)) % 2
    table = counts(y, p)
    for label in LABELS:
        for group in (0, 1):
            assert table[label][group] == sum(
                presentation_label(score, True, (.4, .6)) == label
                for score in p[y == group])


def test_reject_invalid_evidence():
    for p in ([0, np.nan], [-1, .5], [.8], [.5, 2]):
        with pytest.raises(ValueError):
            counts(np.array([0, 1]), np.array(p))


def test_repetition_uses_repeated_windows_not_punctuation_or_word_frequency():
    assert not repeated_passages("word " * 49)
    assert not repeated_passages(" ".join("and item" + str(i) for i in range(75)))
    block = "We followed the same winding path alongside the river every evening. "
    assert repeated_passages((block + block.upper()) * 3)
