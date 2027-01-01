import pandas as pd
import pytest

from ml.preprocessing.dialogue import dialogue_content
from scripts.paired_raid import select_pairs


@pytest.mark.parametrize("text", [
    "Some prose about Person1: a user. Person2: another user.",
    "Speaker 1: Only one person here.",
    "Speaker 01: Hello. speaker #1: Again.",
    "Chapter 1: Night. Chapter 2: Dawn.",
    "User manual: part 2",
])
def test_ordinary_content_is_unchanged(text):
    assert dialogue_content(text) == text


def test_numbered_turns_keep_speech_and_breaks():
    text = "Speaker 1: Wait... really?\nSpeaker #2: Yes! Speaker 1: Thanks."
    assert dialogue_content(text) == "Wait... really?\nYes! Thanks."


def test_raid_pairs_are_complete_and_do_not_cross_domains():
    source = pd.DataFrame([
        ("books", "a", "human", "first"),
        ("books", "a", "gpt4", "second"),
        ("books", "b", "human", "third"),
        ("news", "b", "gpt4", "fourth"),
    ], columns=["domain", "source_id", "model", "text_norm"])
    result = select_pairs(source, set())
    assert list(result.source_id) == ["a", "a"]
    assert list(result.y) == [0, 1]
    with pytest.raises(ValueError, match="Previously evaluated"):
        select_pairs(source, {"a"})
