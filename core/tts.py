"""Reading a meeting summary aloud.

Synthesis itself happens in venv-tts (Python 3.12), because vieneu cannot be
installed beside faster-whisper's 3.9 environment. This module is the 3.9 side:
it prepares the text, drives that subprocess and caches what comes back.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Callable, List, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_PYTHON = os.path.join(_ROOT, "venv-tts", "bin", "python")
WORKER = os.path.join(_ROOT, "tts", "worker.py")

SPEECH_FILE = "summary.speech.m4a"
SPEECH_META = "summary.speech.json"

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


class TTSError(RuntimeError):
    """Synthesis could not produce audio, with a reason fit to show a user."""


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


# --- the audio itself -------------------------------------------------------


def speech_path(directory: str) -> str:
    return os.path.join(directory, SPEECH_FILE)


def speech_meta_path(directory: str) -> str:
    return os.path.join(directory, SPEECH_META)


def text_digest(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def voice_available() -> Optional[str]:
    """Why the voice cannot be used, or None when it can."""
    if not os.path.exists(VENV_PYTHON):
        return "chưa cài giọng đọc — chạy ./setup.sh (cần uv)"
    if not os.path.exists(WORKER):
        return "thiếu tts/worker.py"
    return None


def cached_speech(directory: str, text: str, voice: str) -> Optional[str]:
    """The audio already made for exactly this text and voice, if any."""
    audio, meta = speech_path(directory), speech_meta_path(directory)
    if not (os.path.exists(audio) and os.path.exists(meta)):
        return None
    try:
        with open(meta, encoding="utf-8") as handle:
            recorded = json.load(handle)
    except (OSError, ValueError):
        return None
    if recorded.get("sha256") != text_digest(text) or recorded.get("voice") != voice:
        return None
    return audio


def synthesize(
    directory: str,
    text: str,
    voice: str,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Read `text` aloud into the meeting folder, returning the m4a path.

    Blocks for roughly a third of the audio's own length — 2.7-3.7x realtime
    measured on an M3 Pro — so callers run it off the request thread.
    """
    reason = voice_available()
    if reason:
        raise TTSError(reason)

    spoken = clean_for_speech(text)
    reason = unreadable_reason(spoken)
    if reason:
        raise TTSError(reason)

    workdir = tempfile.mkdtemp(prefix="a2t-tts-")
    try:
        wav_file = _run_worker(workdir, spoken, voice, on_progress)
        out = speech_path(directory)
        _to_m4a(wav_file, out)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    with open(speech_meta_path(directory), "w", encoding="utf-8") as handle:
        json.dump({"sha256": text_digest(text), "voice": voice,
                   "chars": len(spoken)}, handle, ensure_ascii=False)
    return out


def _run_worker(workdir, spoken, voice, on_progress) -> str:
    """Drive the 3.12 subprocess, returning the WAV it wrote."""
    text_file = os.path.join(workdir, "text.txt")
    wav_file = os.path.join(workdir, "speech.wav")
    with open(text_file, "w", encoding="utf-8") as handle:
        handle.write(spoken)

    process = subprocess.Popen(
        [VENV_PYTHON, WORKER, "--text-file", text_file,
         "--out", wav_file, "--voice", voice],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
    )
    error = None
    try:
        for line in process.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                # The HF hub prints an unauthenticated-request warning on every
                # run. Anything that is not JSON is not ours.
                continue
            if message.get("error"):
                error = message["error"]
            elif "chunk" in message and on_progress:
                # Chunk 0 is the model-loading line. It carries the total, which
                # is what puts a number on screen during the eight seconds
                # before any audio exists.
                on_progress(int(message["chunk"]), int(message.get("of") or 0))
        code = process.wait()
    finally:
        if process.poll() is None:
            process.kill()

    if error:
        raise TTSError(error)
    if code != 0 or not os.path.exists(wav_file):
        raise TTSError("không tạo được giọng đọc")
    return wav_file


def _to_m4a(wav_path: str, out_path: str) -> None:
    """48 kHz mono speech: 64 kbps AAC turns 36 MB of WAV into about 3 MB."""
    result = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", wav_path,
         "-c:a", "aac", "-b:a", "64k", out_path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if result.returncode != 0 or not os.path.exists(out_path):
        raise TTSError("ffmpeg không chuyển được sang m4a")
