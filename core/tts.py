"""Reading a meeting summary aloud.

Synthesis itself happens in venv-tts (Python 3.12), because vieneu cannot be
installed beside faster-whisper's 3.9 environment. This module is the 3.9 side:
it prepares the text, drives that subprocess and caches what comes back.
"""

import re
from typing import List, Optional

# The 10 presets that ship with VieNeu-TTS v3 Turbo, in the order the model lists
# them. Hard-coded so that offering a voice does not cost a 2.4 GB model load
# just to read the list back.
VOICES: List[str] = [
    "Ngọc Lan", "Gia Bảo", "Thái Sơn", "Đức Trí", "Mỹ Duyên",
    "Trúc Ly", "Xuân Vĩnh", "Trọng Hữu", "Bình An", "Ngọc Linh",
]
DEFAULT_VOICE = VOICES[0]

# Above this share of CJK the text is not Vietnamese and the voice would produce
# minutes of noise. A Vietnamese summary may legitimately carry a few Japanese
# names, which is why the threshold is not zero.
MAX_CJK_SHARE = 0.15

# Hiragana, katakana, CJK ideographs and Hangul — letters only. CJK punctuation
# is left out on purpose: 【】 are brackets, not evidence of a language.
_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)

_HEADING_MARK = re.compile(r"^\s{0,3}#{1,6}\s*")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_EMPHASIS = re.compile(r"\*{1,3}|_{2,3}|`+|~~")
_QUOTE = re.compile(r"^\s*>\s?")
_RULE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
_SPACES = re.compile(r"[ \t]{2,}")

# Symbols a voice cannot pronounce but that carry meaning in these summaries.
_SPOKEN_SYMBOLS = {
    "→": " sang ", "←": " từ ", "↔": " và ", "⇒": " nên ",
    "【": " ", "】": " ", "・": ", ", "〜": " đến ", "|": ", ",
}

_ENDS_A_SENTENCE = (".", "!", "?", ":", "…")


def clean_for_speech(markdown: str) -> str:
    """Turn a summary into something worth listening to.

    Measured: raw markdown does not break the model, it simply gets voiced — the
    asterisks and the 【】 brackets come out as sound.

    Every line also gains a full stop if it lacks one. A summary's lines are
    sentence-level units, but the chunker downstream packs short ones together
    with a space, so an unterminated heading like `**【Báo cáo Sales】**` is read
    straight into the bullet beneath it.
    """
    lines = []
    for raw in (markdown or "").split("\n"):
        if _RULE.match(raw):
            continue
        line = _clean_line(raw)
        if not line:
            continue
        if not line.endswith(_ENDS_A_SENTENCE):
            line += "."
        lines.append(line)
    return "\n".join(lines)


def _clean_line(raw: str) -> str:
    line = _LINK.sub(r"\1", raw)
    line = _QUOTE.sub("", line)
    line = _HEADING_MARK.sub("", line)
    line = _BULLET.sub("", line)
    line = _EMPHASIS.sub("", line)
    for symbol, spoken in _SPOKEN_SYMBOLS.items():
        line = line.replace(symbol, spoken)
    return _SPACES.sub(" ", line).strip()


def unreadable_reason(text: str) -> Optional[str]:
    """Why this text must not be sent to the voice, or None if it is fine."""
    body = (text or "").strip()
    letters = _LETTER.findall(body)
    if not letters:
        return "không có nội dung để đọc"

    if len(_CJK.findall(body)) / len(letters) > MAX_CJK_SHARE:
        return "bản tóm tắt này không phải tiếng Việt — giọng đọc chỉ đọc tiếng Việt"
    return None
