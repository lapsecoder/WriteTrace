import numpy as np
import pandas as pd
import pytest

from scripts import balanced_lexical as experiment


def test_equal_mass_within_domains_without_changing_domain_totals():
    df = pd.DataFrame({"domain": list("aaaabb"), "label": [0, 0, 0, 1, 0, 1]})
    df["weight"] = experiment.weights(df)
    assert df.groupby(["domain", "label"]).weight.sum().tolist() == [2, 2, 1, 1]
    with pytest.raises(ValueError):
        experiment.weights(df.iloc[:-1])


def test_binary_case_sensitive_features_do_not_count_extra_copies():
    x = experiment.vectorizer().transform(
        ["One two One two", "One two One two One two", "one two one two"]
    )
    assert (x[0] != x[1]).nnz == 0
    assert (x[0] != x[2]).nnz > 0


def test_change_only_when_all_agree_or_dialogue_is_eligible():
    original = np.array([0.55, 0.45, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55])
    values = experiment.guarded(
        original,
        [0.02, 0.98, 0.02, 0.02, 0.11, 0.02, 0.02, 0.02],
        [0.1, 0.9, 0.1, 0.4, 0.1, 0.1, 0.1, 0.1],
        [-8, 8, -7, -8, -8, -8, -8, -8],
        [True] * 5 + [False, True, True],
        [False] * 6 + [True, True],
        [0.55] * 6 + [0.15, 0.55],
    )
    assert values[0] < 0.5 and values[1] > 0.5
    np.testing.assert_array_equal(values[2:6], original[2:6])
    assert values[6] == pytest.approx(0.51)
    assert values[7] == pytest.approx(0.55)


def test_bad_margins_are_rejected():
    for invalid in ([np.nan], [np.inf], [0, 1]):
        with pytest.raises(ValueError):
            experiment.guarded([0.6], [0.05], [0.3], invalid, [True], [False], [0.6])


def test_short_transcript_content_cannot_change_base_result(monkeypatch):
    def fail(*args):
        pytest.fail("Insufficient transcript content should not be rescored")

    monkeypatch.setattr(experiment.trial, "predict", fail)
    text = "Speaker 1: " + "Yes. " * 24 + "Speaker 2: " + "Thanks. " * 24
    output = experiment.candidate(
        [text],
        None,
        np.array([-9.0]),
        np.array([0.55]),
        np.array([0.01]),
        np.array([0.1]),
    )
    assert output[0] == pytest.approx(0.55)


def test_report_separates_domain_and_generator_regressions():
    ok = {"checks": {"live": True, "previous": False}}
    fail = {"checks": {"live": False, "previous": True}}
    report = {
        "set": {**ok, "domains": {"medical": fail}, "generators": {"model": fail}}
    }
    assert experiment.regressions(report, "live") == [
        ("set", "domains", "medical"),
        ("set", "generators", "model"),
    ]
    assert experiment.regressions(report, "previous") == ["set"]


def test_holdout_filter_ignores_case_and_extra_spaces():
    prefix = "first " * 12
    tail = " ending" * 12
    assert experiment.edges(prefix + "abc" + tail) == experiment.edges(
        prefix.upper() + " xyz " + tail
    )


def test_extension_needs_corroboration_and_preserves_transcript_policy():
    texts = ["Prose"] * 4 + ["Speaker 1: yes Speaker 2: no"]
    scores = experiment.extend(
        np.full(5, 0.55),
        np.array([0.1, 0.1, 0.8, 0.95, 0.1]),
        [-8, -7, -8, 8, -9],
        texts,
    )
    assert scores[0] < 0.5
    assert scores[3] > 0.6
    assert list(scores[[1, 2, 4]]) == [0.55, 0.55, 0.55]


def test_missing_results_block_promotion():
    for kind in ("checks", "extension_checks"):
        assert not experiment.release_ready({}, kind)
