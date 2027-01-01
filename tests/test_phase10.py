import numpy as np
import pandas as pd
import pytest

from scripts import phase10 as trial


def test_blend_is_bounded_and_preserves_short_line_layouts():
    assert trial.prose("A single paragraph. " * 30)
    poem = "\n".join(["a line of ten short words across the page today"] * 6)
    assert not trial.prose(poem)
    values = trial.combine([0.8, 0.8, 0.2], [0, 0, 1], [True, False, True])
    np.testing.assert_allclose(values, [0.6, 0.8, 0.4])


@pytest.mark.parametrize("scores", [[float("nan")], [1.2], [-0.1], [0.5, 0.2]])
def test_reject_invalid_or_misaligned_scores(scores):
    with pytest.raises(ValueError):
        trial.combine([0.8], scores, [True])


def test_count_both_new_and_avoided_human_flags():
    frame = pd.DataFrame({"text_norm": ["Example"] * 6, "y": [0, 0, 0, 1, 1, 1]})
    result = trial.compare(
        frame,
        np.array([0.5, 0.55, 0.49, 0.6, 0.8, 0.4]),
        np.array([0.0, 0.0, 1.0, 1.0, 0.8, 0.4]),
    )
    assert result["rescued"] == 2
    assert result["newly_flagged"] == 1
    assert result["candidate"]["fp"] == 1
    assert result["live"]["machine_label_recall"] == 1 / 3
    assert result["candidate"]["machine_label_recall"] == 2 / 3


def test_block_domain_regression_despite_aggregate_gain():
    names = set(trial.NAMES.values()) | {"validation", "old", "fresh"}
    rows = {
        key: {"passed": True, "live": {"fp": 3}, "candidate": {"fp": 2}}
        for key in names
    }
    assert trial.release_ready(rows)
    rows["fresh"]["domains"] = {"poetry": {"passed": False}}
    assert not trial.release_ready(rows)
    del rows["fresh"]
    assert not trial.release_ready(rows)


def test_short_text_abstains_before_experimental_artifacts(monkeypatch):
    def unexpected(*args):
        pytest.fail("Experimental models must not run below 50 words")

    monkeypatch.setattr(trial, "model_bundle", unexpected)
    assert trial.score("word " * 49)["decision"] == "abstain"


def test_reject_previously_evaluated_source(monkeypatch, tmp_path):
    monkeypatch.setattr(trial, "OUT", tmp_path)
    monkeypatch.setattr(trial, "OLD", tmp_path / "first.parquet")
    df = pd.DataFrame({"source_id": ["seen"]})
    df.to_parquet(trial.OLD)
    df.to_parquet(tmp_path / "fresh.parquet")
    monkeypatch.setattr(trial.exp.base, "raid_frame", lambda: df)
    with pytest.raises(ValueError, match="Previously evaluated"):
        trial.fresh_sample()


def test_refinement_weight_limits_dialogue_and_short_lines():
    dialogue = "Speaker 1: are we meeting? Speaker 2: yes, tomorrow."
    short_lines = "\n".join(["short line"] * 5)
    texts = ["regular prose", dialogue, short_lines]
    score = trial.refine([0.8] * 3, [0.2] * 3, texts)
    np.testing.assert_allclose(score, [0.56, 0.62, 0.8])
    with pytest.raises(ValueError):
        trial.refine([0.5], [0.2], texts)


def test_complete_sources_requires_all_models_and_one_human():
    frame = pd.DataFrame(
        [
            (source, model, "books")
            for source in ["a", "b"]
            for model in trial.GENERATORS
        ]
        + [("a", "other", "books")],
        columns=["source_id", "model", "domain"],
    )
    frame = frame.drop(index=7)
    result = trial.complete_sources(frame)
    assert set(result.source_id) == {"a"}
    assert result.y.tolist() == [0, 1, 1, 1]
    with pytest.raises(ValueError, match="Duplicate"):
        trial.complete_sources(pd.concat([frame, frame.iloc[:1]]))


def test_refined_check_blocks_loss_against_first_candidate():
    frame = pd.DataFrame({"text_norm": ["sample"] * 4, "y": [0, 0, 1, 1]})
    # One additional AI detection at 25% disappears at 40%.
    row = trial.compare(
        frame,
        np.array([0.2, 0.8, 0.7, 0.4]),
        np.array([0.1, 0.8, 0.1, 0.9]),
        refined=True,
    )
    assert row["candidate"]["tp"] == row["live"]["tp"]
    assert row["candidate"]["tp"] < row["previous"]["tp"]
    assert not row["passed"]


def test_release_check_blocks_missing_holdout_and_generator_losses():
    names = set(trial.NAMES.values()) | {"validation", "old", "fresh", "remaining"}
    rows = {
        key: {
            "passed": True,
            "live": {"fp": 3},
            "previous": {"fp": 2},
            "candidate": {"fp": 1},
        }
        for key in names
    }
    assert trial.release_ready(rows, refined=True)
    rows["remaining"]["generators"] = {"mistral": {"passed": False}}
    assert not trial.release_ready(rows, refined=True)
    del rows["remaining"]
    assert not trial.release_ready(rows, refined=True)
