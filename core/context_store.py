"""What the meetings are about, kept between sessions.

A transcript of an internal project meeting is full of product names, ticket
references and shorthand that mean nothing to a model seeing them cold. Whisper
writes down something that sounds similar, and the summary then confidently
describes whatever that turned out to be.

One free-text note fixes both ends. It reaches three places:

- Whisper's prompt, which is what stops the names being misheard in the first
  place. Trimmed hard: Whisper conditions on roughly its last 224 tokens.
- The summariser, so the discussion is read in the right frame.
- The translator, so terminology comes out consistent.
"""

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_PATH = "~/.audio2text/context.md"

# Whisper only conditions on the tail of its prompt, and the glossary needs room
# there too. Anything longer is for the language model, not the recogniser.
ASR_HINT_LIMIT = 400


def context_path() -> str:
    return os.path.expanduser(os.environ.get("A2T_CONTEXT_PATH", DEFAULT_PATH))


def load() -> str:
    path = context_path()
    if not os.path.exists(path):
        return ""
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError as exc:
        logger.warning("could not read the context at %s: %s", path, exc)
        return ""


def save(text: str) -> bool:
    """Write the context note. Returns whether it landed on disk."""
    path = context_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write((text or "").strip())
        return True
    except OSError as exc:
        logger.warning("could not write the context to %s: %s", path, exc)
        return False


def asr_hint(text: Optional[str], limit: int = ASR_HINT_LIMIT) -> Optional[str]:
    """The part of the context worth giving Whisper.

    Only the opening survives, cut at a line break so a name is never chopped in
    half — a truncated proper noun would teach the recogniser the wrong spelling,
    which is the opposite of the point.
    """
    text = (text or "").strip()
    if not text:
        return None
    if len(text) <= limit:
        return text

    cut = text[:limit]
    for separator in ("\n", "。", ". "):
        index = cut.rfind(separator)
        if index > limit // 2:
            return cut[:index].strip()
    return cut.strip()


def summary_hint(text: Optional[str]) -> str:
    """The context as a preamble for the summariser and the translator."""
    text = (text or "").strip()
    if not text:
        return ""
    return "Bối cảnh công ty và dự án (dùng để hiểu đúng nội dung):\n" + text + "\n\n"
