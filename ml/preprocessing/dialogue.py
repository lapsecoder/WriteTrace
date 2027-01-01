"""Detect numbered transcript metadata without changing model inputs."""
import re

_TAG = re.compile(r"(?<!\S)(speaker|person|participant|interviewee|user|agent)[ \t]*#?(\d{1,3})[ \t]*:[ \t]+", re.I)


def is_numbered_dialogue(text: str) -> bool:
    """Require an initial turn marker and at least two distinct speakers."""
    if not _TAG.match(text):
        return False
    tags = {(m.group(1).casefold(), int(m.group(2))) for m in _TAG.finditer(text)}
    return len(tags) >= 2


def dialogue_content(text: str) -> str:
    """Experimental scoring view only. Never rewrite the submitted draft."""
    if not is_numbered_dialogue(text):
        return text
    return _TAG.sub("", text)
