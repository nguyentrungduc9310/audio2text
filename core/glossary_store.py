"""A glossary that survives closing the app.

Whisper mishears proper nouns worse than anything else, and in a company the
same handful of names comes up every single day. The glossary that fixes that
used to live in a text box that emptied on every restart, so in practice it was
never filled in — and automatic capture, which never opens the sidebar at all,
could not have used it anyway.

Stored as JSON rather than the `source=target` text the UI shows, so a stray
newline in the editor cannot corrupt the file.
"""

import json
import logging
import os
from typing import Dict

logger = logging.getLogger(__name__)

DEFAULT_PATH = "~/.audio2text/glossary.json"


def glossary_path() -> str:
    return os.path.expanduser(os.environ.get("A2T_GLOSSARY_PATH", DEFAULT_PATH))


def parse_glossary(text: str) -> Dict[str, str]:
    """Read the `source=target` lines the sidebar edits.

    A line with no separator maps a term to itself: that is still useful, since
    source terms are fed to Whisper as hotwords even when nothing is renamed.
    """
    terms = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        source, separator, target = line.partition("=")
        source = source.strip()
        if not source:
            continue
        target = target.strip() if separator else source
        terms[source] = target or source
    return terms


def format_glossary(terms: Dict[str, str]) -> str:
    return "\n".join(f"{source}={target}" for source, target in (terms or {}).items())


def load() -> Dict[str, str]:
    path = glossary_path()
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        logger.warning("could not read the glossary at %s: %s", path, exc)
        return {}

    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items() if str(k).strip()}


def save(terms: Dict[str, str]) -> bool:
    """Write the glossary. Returns whether it landed on disk."""
    path = glossary_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(terms or {}, handle, ensure_ascii=False, indent=2)
        return True
    except OSError as exc:
        logger.warning("could not write the glossary to %s: %s", path, exc)
        return False
