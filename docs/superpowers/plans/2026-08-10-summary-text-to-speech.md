# Summary text-to-speech implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Put a play button on the meeting tab that reads `summary.md` aloud in Vietnamese.

**Architecture:** `vieneu` cannot be installed next to audio2text (Python 3.9 vs 3.11+), so synthesis runs in a second virtualenv driven as a subprocess. `core/tts.py` (3.9 side) cleans the markdown, spawns `tts/worker.py` (3.12 side), reads chunk progress off its stdout, converts the WAV to m4a, and caches the result in the meeting folder. The server exposes start/status/audio; the Streamlit player is rendered outside the auto-refreshing fragment so playback survives.

**Tech Stack:** vieneu 3.0.11 (VieNeu-TTS v3 Turbo, ONNX Runtime CPU), uv, ffmpeg, FastAPI, Streamlit 1.50.

## Global Constraints

- `venv-tts/` is Python **3.12** (`vieneu` requires `>=3.11,<3.13`). The main `venv/` is 3.9.6 and must not gain any TTS dependency.
- `tts/worker.py` must not import anything from `core/` — `core/__init__.py` pulls in `faster_whisper`, absent from `venv-tts/`.
- Only one synthesis job runs at a time; the model holds **2.4 GB** resident while alive and the process must exit when done.
- Every endpoint taking a `directory` resolves it through `server._meeting_dir()`.
- All user-facing strings are Vietnamese, matching the rest of `app.py`.
- Voice ids are the exact preset strings: `Ngọc Lan`, `Gia Bảo`, `Thái Sơn`, `Đức Trí`, `Mỹ Duyên`, `Trúc Ly`, `Xuân Vĩnh`, `Trọng Hữu`, `Bình An`, `Ngọc Linh`.
- `vieneu` API: `Vieneu(mode="v3turbo")` is a factory; the instance exposes `infer(text, voice=..., max_chars=384, silence_p=0.15) -> np.ndarray` and `sample_rate`.

---

## File structure

| File | Responsibility |
|---|---|
| `tts/worker.py` (new) | 3.12 side. text file → WAV, one JSON progress line per chunk. |
| `tts/requirements.txt` (new) | `vieneu==3.0.11`, `soundfile>=0.13` |
| `core/tts.py` (new) | 3.9 side. Cleaning, CJK guard, cache paths, spawn + ffmpeg. |
| `core/__init__.py` | export the new module |
| `server.py` | three endpoints + job state dict |
| `app.py` | sidebar voice picker, play button, player area, progress fragment |
| `setup.sh` | build `venv-tts/` with uv |
| `tests/test_tts.py` (new) | cleaning, guard, cache, command building |

---

### Task 1: The worker and its virtualenv

**Files:**
- Create: `tts/worker.py`, `tts/requirements.txt`
- Modify: `setup.sh`

**Interfaces:**
- Produces: `python tts/worker.py --text-file P --out W --voice V` writes a WAV to `W` and prints `{"chunk": n, "of": m}` per chunk, then `{"done": true, "seconds": s}`. Exit 0 on success; on failure prints `{"error": "..."}` and exits 1.

- [ ] **Step 1: Write `tts/requirements.txt`**

```
vieneu==3.0.11
soundfile>=0.13
```

- [ ] **Step 2: Write `tts/worker.py`**

```python
"""Vietnamese speech synthesis, run under venv-tts (Python 3.12).

Kept outside the ``core`` package deliberately: importing anything from there
executes ``core/__init__.py``, which needs faster-whisper and the rest of the
3.9 environment. This file talks to the caller through argv and JSON on stdout,
the same arrangement as desktop/recorder/a2t-record.swift.
"""

import argparse
import json
import re
import sys

# vieneu chunks internally at 384 chars. We chunk first anyway, so that progress
# can be reported per chunk — a six-minute summary is otherwise two silent
# minutes.
MAX_CHARS = 350

_SENTENCE_END = re.compile(r"(?<=[.!?…:])\s+|\n+")


def split_text(text, max_chars=MAX_CHARS):
    """Sentence-aware chunks, greedily packed up to max_chars."""
    pieces = []
    for sentence in _SENTENCE_END.split(text.strip()):
        piece = sentence.strip()
        while len(piece) > max_chars:
            pieces.append(piece[:max_chars])
            piece = piece[max_chars:].strip()
        if piece:
            pieces.append(piece)

    chunks, current = [], ""
    for piece in pieces:
        if not current:
            current = piece
        elif len(current) + 1 + len(piece) <= max_chars:
            current += " " + piece
        else:
            chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


def emit(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(prog="tts-worker")
    parser.add_argument("--text-file", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--voice", default="Ngọc Lan")
    parser.add_argument("--max-chars", type=int, default=MAX_CHARS)
    args = parser.parse_args()

    with open(args.text_file, encoding="utf-8") as handle:
        text = handle.read()

    chunks = split_text(text, args.max_chars)
    if not chunks:
        emit({"error": "không có nội dung để đọc"})
        return 1

    import numpy as np
    import soundfile as sf
    from vieneu import Vieneu

    emit({"chunk": 0, "of": len(chunks), "stage": "loading"})
    tts = Vieneu(mode="v3turbo")
    rate = int(getattr(tts, "sample_rate", 48000) or 48000)

    # A breath between chunks, otherwise sentences run into each other.
    gap = np.zeros(int(rate * 0.25), dtype="float32")

    parts = []
    for index, chunk in enumerate(chunks, start=1):
        audio = tts.infer(chunk, voice=args.voice)
        parts.append(np.asarray(audio, dtype="float32"))
        parts.append(gap)
        emit({"chunk": index, "of": len(chunks)})

    combined = np.concatenate(parts) if parts else np.zeros(0, dtype="float32")
    peak = float(np.max(np.abs(combined))) if combined.size else 0.0
    if peak > 1e-6:
        combined = (combined * (0.97 / peak)).astype("float32")

    sf.write(args.out, combined, rate)
    emit({"done": True, "seconds": round(len(combined) / rate, 1)})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # the caller only ever sees stdout
        emit({"error": f"{type(exc).__name__}: {exc}"})
        sys.exit(1)
```

- [ ] **Step 3: Add the venv step to `setup.sh`**

Insert after the ffmpeg check, before `python3 -m venv venv`:

```bash
# -----------------------------
# Vietnamese TTS (optional)
# -----------------------------
echo ""
echo "Checking Vietnamese text-to-speech..."

if command -v uv &> /dev/null; then
    if [ ! -x "venv-tts/bin/python" ]; then
        # vieneu needs Python 3.11/3.12 and the main venv is 3.9, so it gets
        # an environment of its own. uv fetches the interpreter if missing.
        uv venv --python 3.12 venv-tts \
            && uv pip install --python venv-tts/bin/python -r tts/requirements.txt \
            || echo "TTS setup failed — the app still runs, the read-aloud button will not."
    fi
    if [[ "$OSTYPE" == "darwin"* ]] && ! brew list libsndfile &> /dev/null; then
        brew install libsndfile
    fi
else
    echo "uv not found — skipping the read-aloud voice."
    echo "  brew install uv && ./setup.sh   to enable it later."
fi
```

- [ ] **Step 4: Build the environment and check the worker end to end**

```bash
uv venv --python 3.12 venv-tts
uv pip install --python venv-tts/bin/python -r tts/requirements.txt
printf 'Xin chào, đây là bản thử nghiệm đọc tóm tắt cuộc họp.' > /tmp/tts-check.txt
./venv-tts/bin/python tts/worker.py --text-file /tmp/tts-check.txt --out /tmp/tts-check.wav
ffprobe -v error -show_entries format=duration -of csv=p=0 /tmp/tts-check.wav
```

Expected: progress lines then `{"done": true, ...}`, and a WAV of roughly 3–5 seconds.

- [ ] **Step 5: Commit**

```bash
git add tts/ setup.sh
git commit -m "feat(tts): vieneu worker in its own python 3.12 venv"
```

---

### Task 2: Cleaning the markdown, and refusing what cannot be read

**Files:**
- Create: `core/tts.py`, `tests/test_tts.py`

**Interfaces:**
- Produces: `clean_for_speech(markdown: str) -> str`, `unreadable_reason(text: str) -> Optional[str]`, `VOICES: List[str]`, `DEFAULT_VOICE: str`.

- [ ] **Step 1: Write the failing tests**

```python
import pytest

from core import tts


class TestCleaning:

    def test_it_strips_heading_and_emphasis_markers(self):
        assert tts.clean_for_speech("## Nội dung chính") == "Nội dung chính."
        assert "**" not in tts.clean_for_speech("**【Báo cáo Sales】**")

    def test_a_heading_gains_a_full_stop_so_the_voice_pauses(self):
        assert tts.clean_for_speech("### Quyết định").endswith(".")

    def test_it_does_not_double_the_full_stop(self):
        assert tts.clean_for_speech("## Xong.") == "Xong."

    def test_bullets_lose_their_dash(self):
        assert tts.clean_for_speech("- Đại học Hakodate") == "Đại học Hakodate"

    def test_arrows_become_words(self):
        spoken = tts.clean_for_speech("Volleyball ↔ Judo, giấy → app")
        assert "↔" not in spoken and "→" not in spoken

    def test_link_syntax_keeps_only_the_label(self):
        assert tts.clean_for_speech("[biên bản](http://x/y)") == "biên bản"

    def test_blank_lines_do_not_become_empty_sentences(self):
        assert tts.clean_for_speech("A\n\n\nB") == "A\nB"


class TestGuard:

    def test_vietnamese_is_readable(self):
        assert tts.unreadable_reason("Cuộc họp hôm nay bàn về tiến độ dự án.") is None

    def test_japanese_is_refused(self):
        reason = tts.unreadable_reason("おはようございます。神田さん戻ってくるんで始めましょう。")
        assert reason and "tiếng Việt" in reason

    def test_a_few_japanese_names_inside_vietnamese_are_fine(self):
        text = "Trường THPT 目黒 được cấp ngân sách lớn từ dự án của Tokyo trong năm nay."
        assert tts.unreadable_reason(text) is None

    def test_empty_text_is_refused(self):
        assert tts.unreadable_reason("   ") is not None
```

- [ ] **Step 2: Run them and watch them fail**

Run: `./venv/bin/python -m pytest tests/test_tts.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'core.tts'`

- [ ] **Step 3: Write `core/tts.py` (cleaning half only)**

```python
"""Reading a meeting summary aloud.

Synthesis itself happens in venv-tts (Python 3.12) because vieneu cannot be
installed beside faster-whisper's 3.9 environment; this module is the 3.9 side
that prepares the text, drives that subprocess and caches what comes back.
"""

import re
from typing import List, Optional

# The 10 presets that ship with VieNeu-TTS v3 Turbo, in the order the model
# lists them. Hard-coded so that offering a voice does not cost a 2.4 GB model
# load just to read the list back.
VOICES: List[str] = [
    "Ngọc Lan", "Gia Bảo", "Thái Sơn", "Đức Trí", "Mỹ Duyên",
    "Trúc Ly", "Xuân Vĩnh", "Trọng Hữu", "Bình An", "Ngọc Linh",
]
DEFAULT_VOICE = VOICES[0]

# Above this share of CJK the text is not Vietnamese and the voice would produce
# minutes of noise. A summary may legitimately carry a few Japanese names.
MAX_CJK_SHARE = 0.15

_CJK = re.compile(r"[　-ヿ㐀-䶿一-鿿＀-￯]")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)

_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.MULTILINE)
_EMPHASIS = re.compile(r"(\*{1,3}|_{2,3}|`+|~~)")
_QUOTE = re.compile(r"^\s*>\s?", re.MULTILINE)
_BLANK_RUN = re.compile(r"\n{2,}")
_SPACES = re.compile(r"[ \t]{2,}")

# Symbols a voice cannot pronounce but that carry meaning in these summaries.
_SPOKEN_SYMBOLS = {
    "→": " sang ", "←": " từ ", "↔": " và ", "⇒": " nên ",
    "【": " ", "】": " ", "・": ", ", "〜": " đến ",
    "|": ", ", "%": " phần trăm ",
}


def clean_for_speech(markdown: str) -> str:
    """Turn a summary into something worth listening to.

    Measured: raw markdown does not break the model, it simply gets voiced —
    the asterisks and the 【】 brackets are read out as sound.
    """
    text = markdown or ""
    text = _LINK.sub(r"\1", text)
    text = _QUOTE.sub("", text)
    text = _BULLET.sub("", text)
    # A heading is a sentence with no full stop; without one the voice runs it
    # into the paragraph that follows.
    text = _HEADING.sub("", text)
    text = _EMPHASIS.sub("", text)
    for symbol, spoken in _SPOKEN_SYMBOLS.items():
        text = text.replace(symbol, spoken)

    lines = []
    for line in text.split("\n"):
        line = _SPACES.sub(" ", line).strip()
        if not line:
            continue
        if _is_heading_like(markdown, line) and not line.endswith((".", "!", "?", ":")):
            line += "."
        lines.append(line)
    return _BLANK_RUN.sub("\n", "\n".join(lines)).strip()


def _is_heading_like(original: str, line: str) -> bool:
    """True when this line came from a markdown heading."""
    for raw in original.split("\n"):
        if raw.lstrip().startswith("#") and raw.lstrip("# \t").strip():
            stripped = _EMPHASIS.sub("", raw.lstrip("# \t")).strip()
            for symbol, spoken in _SPOKEN_SYMBOLS.items():
                stripped = stripped.replace(symbol, spoken)
            if _SPACES.sub(" ", stripped).strip() == line.rstrip("."):
                return True
    return False


def unreadable_reason(text: str) -> Optional[str]:
    """Why this text must not be sent to the voice, or None if it is fine."""
    body = (text or "").strip()
    if not body:
        return "không có nội dung để đọc"

    letters = _LETTER.findall(body)
    if not letters:
        return "không có nội dung để đọc"
    share = len(_CJK.findall(body)) / len(letters)
    if share > MAX_CJK_SHARE:
        return (
            "bản tóm tắt này không phải tiếng Việt — giọng đọc chỉ hỗ trợ tiếng Việt"
        )
    return None
```

- [ ] **Step 4: Run the tests**

Run: `./venv/bin/python -m pytest tests/test_tts.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add core/tts.py tests/test_tts.py
git commit -m "feat(tts): clean a summary for speech, refuse what is not Vietnamese"
```

---

### Task 3: Synthesis, conversion and cache

**Files:**
- Modify: `core/tts.py`, `tests/test_tts.py`, `core/__init__.py`

**Interfaces:**
- Consumes: `clean_for_speech`, `unreadable_reason`, `VOICES`, `DEFAULT_VOICE` from Task 2; `tts/worker.py` from Task 1.
- Produces:
  - `speech_path(directory: str) -> str` — `<dir>/summary.speech.m4a`
  - `voice_available() -> Optional[str]` — reason the voice cannot be used, or None
  - `cached_speech(directory: str, text: str, voice: str) -> Optional[str]` — the m4a if it still matches
  - `synthesize(directory: str, text: str, voice: str, on_progress=None) -> str` — raises `TTSError`
  - `class TTSError(RuntimeError)`

- [ ] **Step 1: Write the failing tests**

```python
import json
import os

from core import tts


class TestCache:

    def test_nothing_cached_for_a_fresh_folder(self, tmp_path):
        assert tts.cached_speech(str(tmp_path), "xin chào", tts.DEFAULT_VOICE) is None

    def test_a_matching_cache_is_returned(self, tmp_path):
        _write_cache(tmp_path, "xin chào", tts.DEFAULT_VOICE)
        assert tts.cached_speech(str(tmp_path), "xin chào", tts.DEFAULT_VOICE)

    def test_changed_text_invalidates_it(self, tmp_path):
        _write_cache(tmp_path, "xin chào", tts.DEFAULT_VOICE)
        assert tts.cached_speech(str(tmp_path), "chào nhé", tts.DEFAULT_VOICE) is None

    def test_a_different_voice_invalidates_it(self, tmp_path):
        _write_cache(tmp_path, "xin chào", tts.DEFAULT_VOICE)
        assert tts.cached_speech(str(tmp_path), "xin chào", "Bình An") is None

    def test_a_missing_audio_file_invalidates_it(self, tmp_path):
        _write_cache(tmp_path, "xin chào", tts.DEFAULT_VOICE)
        os.remove(tts.speech_path(str(tmp_path)))
        assert tts.cached_speech(str(tmp_path), "xin chào", tts.DEFAULT_VOICE) is None


def _write_cache(tmp_path, text, voice):
    open(tts.speech_path(str(tmp_path)), "wb").write(b"fake m4a")
    with open(tts.speech_meta_path(str(tmp_path)), "w", encoding="utf-8") as handle:
        json.dump({"sha256": tts.text_digest(text), "voice": voice}, handle)


class TestAvailability:

    def test_it_reports_a_missing_venv(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tts, "VENV_PYTHON", str(tmp_path / "nope"))
        assert "setup.sh" in tts.voice_available()

    def test_a_present_venv_is_fine(self, tmp_path, monkeypatch):
        fake = tmp_path / "python"
        fake.write_text("")
        fake.chmod(0o755)
        monkeypatch.setattr(tts, "VENV_PYTHON", str(fake))
        monkeypatch.setattr(tts, "WORKER", str(fake))
        assert tts.voice_available() is None


class TestSynthesis:

    def test_progress_lines_are_reported(self, tmp_path, monkeypatch):
        seen = []
        _fake_worker(monkeypatch, tmp_path, lines=[
            '{"chunk": 1, "of": 2}', '{"chunk": 2, "of": 2}', '{"done": true}',
        ])
        tts.synthesize(str(tmp_path), "xin chào", tts.DEFAULT_VOICE,
                       on_progress=lambda done, total: seen.append((done, total)))
        assert seen == [(1, 2), (2, 2)]

    def test_a_worker_error_is_raised_with_its_message(self, tmp_path, monkeypatch):
        _fake_worker(monkeypatch, tmp_path, lines=['{"error": "model hỏng"}'], code=1)
        try:
            tts.synthesize(str(tmp_path), "xin chào", tts.DEFAULT_VOICE)
        except tts.TTSError as exc:
            assert "model hỏng" in str(exc)
        else:
            raise AssertionError("expected TTSError")

    def test_it_refuses_text_it_cannot_read(self, tmp_path, monkeypatch):
        _fake_worker(monkeypatch, tmp_path, lines=['{"done": true}'])
        try:
            tts.synthesize(str(tmp_path), "おはようございます。", tts.DEFAULT_VOICE)
        except tts.TTSError as exc:
            assert "tiếng Việt" in str(exc)
        else:
            raise AssertionError("expected TTSError")
```

`_fake_worker` replaces the subprocess so no model is ever loaded:

```python
def _fake_worker(monkeypatch, tmp_path, lines, code=0):
    """Stand in for the 3.12 worker and for ffmpeg."""
    monkeypatch.setattr(tts, "VENV_PYTHON", "/usr/bin/true")
    monkeypatch.setattr(tts, "WORKER", "/dev/null")
    monkeypatch.setattr(tts, "voice_available", lambda: None)

    class FakeProcess:
        def __init__(self):
            self.stdout = iter(line + "\n" for line in lines)
            self.returncode = code

        def wait(self):
            return code

        def kill(self):
            pass

    monkeypatch.setattr(tts.subprocess, "Popen", lambda *a, **k: FakeProcess())
    monkeypatch.setattr(tts, "_to_m4a", lambda wav, out: open(out, "wb").write(b"m4a"))
```

- [ ] **Step 2: Run and watch them fail**

Run: `./venv/bin/python -m pytest tests/test_tts.py -q`
Expected: FAIL, `AttributeError: module 'core.tts' has no attribute 'cached_speech'`

- [ ] **Step 3: Extend `core/tts.py`**

```python
import hashlib
import json
import os
import subprocess
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_PYTHON = os.path.join(_ROOT, "venv-tts", "bin", "python")
WORKER = os.path.join(_ROOT, "tts", "worker.py")

SPEECH_FILE = "summary.speech.m4a"
SPEECH_META = "summary.speech.json"


class TTSError(RuntimeError):
    """Synthesis could not produce audio, with a reason fit to show a user."""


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


def synthesize(directory, text, voice, on_progress=None) -> str:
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
    text_file = os.path.join(workdir, "text.txt")
    wav_file = os.path.join(workdir, "speech.wav")
    with open(text_file, "w", encoding="utf-8") as handle:
        handle.write(spoken)

    error = None
    process = subprocess.Popen(
        [VENV_PYTHON, WORKER, "--text-file", text_file,
         "--out", wav_file, "--voice", voice],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
    )
    try:
        for line in process.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if message.get("error"):
                error = message["error"]
            elif message.get("chunk") and on_progress:
                on_progress(int(message["chunk"]), int(message.get("of") or 0))
        code = process.wait()
    finally:
        if process.poll() is None:
            process.kill()

    if error:
        raise TTSError(error)
    if code != 0 or not os.path.exists(wav_file):
        raise TTSError("không tạo được giọng đọc")

    out = speech_path(directory)
    _to_m4a(wav_file, out)
    with open(speech_meta_path(directory), "w", encoding="utf-8") as handle:
        json.dump({"sha256": text_digest(text), "voice": voice,
                   "chars": len(spoken)}, handle, ensure_ascii=False)

    for path in (text_file, wav_file):
        try:
            os.remove(path)
        except OSError:
            pass
    try:
        os.rmdir(workdir)
    except OSError:
        pass
    return out


def _to_m4a(wav_path: str, out_path: str) -> None:
    """48 kHz mono speech: 64 kbps AAC turns 36 MB of WAV into about 3 MB."""
    result = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", wav_path,
         "-c:a", "aac", "-b:a", "64k", out_path],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or not os.path.exists(out_path):
        raise TTSError("ffmpeg không chuyển được sang m4a")
```

- [ ] **Step 4: Export it from `core/__init__.py`**

Append after the `glossary_store` import:

```python
from core import tts
```

- [ ] **Step 5: Run the whole suite**

Run: `./venv/bin/python -m pytest tests/ -q`
Expected: PASS, no regressions.

- [ ] **Step 6: Commit**

```bash
git add core/tts.py core/__init__.py tests/test_tts.py
git commit -m "feat(tts): drive the worker, convert to m4a, cache per text and voice"
```

---

### Task 4: Server endpoints

**Files:**
- Modify: `server.py`
- Test: `tests/test_server_meeting.py`

**Interfaces:**
- Consumes: `core.tts` from Task 3, `server._meeting_dir` (existing).
- Produces:
  - `POST /meeting/tts` body `{directory, voice}` → `{ok, state}`
  - `GET /meeting/tts/status?directory=` → `{state, done, total, error}` where `state` is one of `idle`, `running`, `ready`, `error`
  - `GET /meeting/tts/audio?directory=` → `FileResponse` or 404

- [ ] **Step 1: Write the failing tests** in `tests/test_server_meeting.py`

```python
class TestReadAloud:

    def test_it_refuses_a_folder_outside_the_meetings_base(self, meetings_dir):
        result = server.meeting_tts(server.MeetingTTSRequest(directory="/etc"))
        assert result["ok"] is False

    def test_a_cached_file_is_ready_without_synthesising(self, meetings_dir, monkeypatch):
        folder = meetings_dir / "2026-08-10-0801"
        folder.mkdir()
        (folder / "summary.md").write_text("Xin chào.", encoding="utf-8")
        monkeypatch.setattr(server.tts, "cached_speech", lambda *a: str(folder / "x.m4a"))

        result = server.meeting_tts(server.MeetingTTSRequest(directory=str(folder)))

        assert result["state"] == "ready"

    def test_a_missing_summary_is_reported(self, meetings_dir):
        folder = meetings_dir / "2026-08-10-0802"
        folder.mkdir()

        result = server.meeting_tts(server.MeetingTTSRequest(directory=str(folder)))

        assert result["ok"] is False and "summary" in result["error"].lower()

    def test_status_of_an_untouched_meeting_is_idle(self, meetings_dir):
        folder = meetings_dir / "2026-08-10-0803"
        folder.mkdir()
        assert server.meeting_tts_status(str(folder))["state"] == "idle"
```

- [ ] **Step 2: Run and watch them fail**

Run: `./venv/bin/python -m pytest tests/test_server_meeting.py -k ReadAloud -q`
Expected: FAIL, `AttributeError: module 'server' has no attribute 'MeetingTTSRequest'`

- [ ] **Step 3: Implement in `server.py`**

Add `from fastapi.responses import FileResponse` to the existing response import, `from core import tts`, then after the `/meeting/handoff` endpoint:

```python
# --- reading a summary aloud -------------------------------------------------

# Synthesis holds a 2.4 GB model while it runs, so exactly one job exists at a
# time and the next request replaces it rather than stacking beside it.
_tts_job: Dict[str, object] = {"directory": None, "state": "idle",
                               "done": 0, "total": 0, "error": None}
_tts_lock = threading.Lock()


class MeetingTTSRequest(BaseModel):
    directory: str
    voice: Optional[str] = None


def _summary_text(directory: str) -> Optional[str]:
    path = os.path.join(directory, "summary.md")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _run_tts(directory: str, text: str, voice: str) -> None:
    def progress(done, total):
        with _tts_lock:
            _tts_job.update(done=done, total=total)

    try:
        tts.synthesize(directory, text, voice, on_progress=progress)
    except Exception as exc:
        with _tts_lock:
            _tts_job.update(state="error", error=str(exc))
        return
    with _tts_lock:
        _tts_job.update(state="ready", error=None)


@app.post("/meeting/tts")
def meeting_tts(req: MeetingTTSRequest):
    """Start reading this meeting's summary aloud, or report it is already done."""
    target = _meeting_dir(req.directory)
    if target is None:
        return {"ok": False, "error": "không mở được thư mục này"}

    text = _summary_text(target)
    if text is None:
        return {"ok": False, "error": "chưa có summary.md để đọc"}

    voice = req.voice or tts.DEFAULT_VOICE
    if tts.cached_speech(target, text, voice):
        with _tts_lock:
            _tts_job.update(directory=target, state="ready", done=0, total=0,
                            error=None)
        return {"ok": True, "state": "ready"}

    reason = tts.voice_available()
    if reason:
        return {"ok": False, "error": reason}

    with _tts_lock:
        if _tts_job["state"] == "running" and _tts_job["directory"] != target:
            return {"ok": False, "error": "đang đọc một cuộc họp khác, đợi chút"}
        _tts_job.update(directory=target, state="running", done=0, total=0,
                        error=None)

    threading.Thread(target=_run_tts, args=(target, text, voice),
                     daemon=True).start()
    return {"ok": True, "state": "running"}


@app.get("/meeting/tts/status")
def meeting_tts_status(directory: str):
    """Where the read-aloud job for this meeting stands."""
    target = _meeting_dir(directory)
    if target is None:
        return {"state": "idle"}
    with _tts_lock:
        if _tts_job["directory"] != target:
            return {"state": "idle"}
        return {"state": _tts_job["state"], "done": _tts_job["done"],
                "total": _tts_job["total"], "error": _tts_job["error"]}


@app.get("/meeting/tts/audio")
def meeting_tts_audio(directory: str):
    """The finished m4a, for the browser's audio element."""
    target = _meeting_dir(directory)
    if target is None:
        return {"error": "không mở được thư mục này"}
    path = tts.speech_path(target)
    if not os.path.exists(path):
        return {"error": "chưa có giọng đọc"}
    return FileResponse(path, media_type="audio/mp4",
                        filename=os.path.basename(target) + ".m4a")
```

- [ ] **Step 4: Run the tests**

Run: `./venv/bin/python -m pytest tests/test_server_meeting.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add server.py tests/test_server_meeting.py
git commit -m "feat(tts): start, status and audio endpoints for a meeting summary"
```

---

### Task 5: The button, the player and the progress bar

**Files:**
- Modify: `app.py`

**Interfaces:**
- Consumes: the three endpoints from Task 4, `core.tts.VOICES` and `DEFAULT_VOICE` from Task 2.

- [ ] **Step 1: Add the sidebar voice picker**

Beside the other post-processing settings, after the `meeting_kind` selectbox:

```python
# Reading a summary aloud. Not persisted like the glossary is — a wrong voice
# costs one click, an empty glossary costs a wrong transcript.
tts_voice = st.sidebar.selectbox(
    "Giọng đọc", TTS_VOICES,
    index=0,
    help="Giọng dùng khi bấm 🔊 Nghe ở tab Cuộc họp.",
)
```

with, near the other constants at the top of `app.py`:

```python
from core.tts import VOICES as TTS_VOICES
```

- [ ] **Step 2: Add the play button inside the meeting expander**

In `_render_meeting_list`, replace the download button block so the summary view
also offers listening:

```python
                is_summary = what in ("summary", "original")
                st.markdown(content["content"] if is_summary
                            else f"```\n{content['content']}\n```")
                col_dl, col_play = st.columns(2)
                with col_dl:
                    st.download_button(
                        "Tải về", content["content"],
                        file_name=f"{meeting['name']}-{what}.md" if is_summary
                        else f"{meeting['name']}-transcript.txt",
                        key=f"dl_{meeting['name']}_{what}",
                        use_container_width=True,
                    )
                with col_play:
                    # Only the Vietnamese summary: transcript.txt and
                    # summary.original.md are in whatever language was spoken,
                    # and this voice reads Vietnamese.
                    if what == "summary":
                        if st.button("🔊 Nghe", key=f"tts_{meeting['name']}",
                                     use_container_width=True):
                            st.session_state["tts_dir"] = meeting["directory"]
                            st.session_state["tts_name"] = meeting["name"]
                            st.session_state["tts_started"] = False
                            st.rerun(scope="app")
```

- [ ] **Step 3: Add the player area above the list**

In `with tab_meeting:`, between `st.subheader("Các cuộc họp gần đây")` and the
list fragment:

```python
        # The player has to live outside the list fragment. Inside it, the
        # run_every=5 refresh rebuilds the audio element every five seconds and
        # playback dies a few seconds in.
        _render_tts_player()
```

and the function itself, next to `_render_meeting_list`:

```python
def _render_tts_player():
    """The read-aloud strip: start the job, show progress, then the player."""
    directory = st.session_state.get("tts_dir")
    if not directory:
        return

    name = st.session_state.get("tts_name", "")
    if not st.session_state.get("tts_started"):
        result = _meeting_post("/meeting/tts", {
            "directory": directory, "voice": tts_voice,
        })
        st.session_state["tts_started"] = True
        if not result.get("ok"):
            st.session_state["tts_error"] = result.get(
                "error", "không tạo được giọng đọc")

    error = st.session_state.get("tts_error")
    if error:
        st.warning(f"🔊 {display_name(name)}: {error}")
        if st.button("Đóng", key="tts_dismiss"):
            _clear_tts_state()
            st.rerun(scope="app")
        return

    state = _meeting_get("/meeting/tts/status", directory=directory)
    if state.get("state") == "error":
        st.session_state["tts_error"] = state.get("error", "không tạo được giọng đọc")
        st.rerun(scope="app")
    elif state.get("state") == "running":
        _tts_progress()
    elif state.get("state") == "ready":
        st.caption(f"🔊 {display_name(name)}")
        audio = _meeting_bytes("/meeting/tts/audio", directory=directory)
        if audio:
            st.audio(audio, format="audio/mp4")
        else:
            st.caption("Không tải được file âm thanh.")
        if st.button("Đóng", key="tts_close"):
            _clear_tts_state()
            st.rerun(scope="app")


def _clear_tts_state():
    for key in ("tts_dir", "tts_name", "tts_started", "tts_error"):
        st.session_state.pop(key, None)


# Its own fragment so the progress bar can tick without redrawing the page —
# and so that when it finishes, the player below is drawn by the outer script
# rather than inside a fragment that keeps refreshing.
@st.fragment(run_every=2)
def _tts_progress():
    directory = st.session_state.get("tts_dir")
    if not directory:
        return
    state = _meeting_get("/meeting/tts/status", directory=directory)
    if state.get("state") in ("ready", "error"):
        st.rerun(scope="app")
        return
    done, total = int(state.get("done") or 0), int(state.get("total") or 0)
    share = done / total if total else 0.0
    st.progress(share, text=f"Đang tạo giọng đọc… {done}/{total or '?'} đoạn")
```

- [ ] **Step 4: Add the bytes helper beside `_meeting_get`**

```python
def _meeting_bytes(path, **params):
    """Fetch a binary artefact — st.audio needs the bytes, not a URL."""
    try:
        r = requests.get(f"{API_URL}{path}", params=params, timeout=60)
        return r.content if r.status_code == 200 else None
    except Exception:
        return None
```

- [ ] **Step 5: Check it by hand**

```bash
./start.sh
```

Open the Cuộc họp tab, expand a finished meeting, keep the "Tóm tắt" view, press
🔊 Nghe. Expected: a progress bar counting chunks, then a player. Leave it
playing for 30 seconds and confirm the five-second list refresh does not
interrupt it.

- [ ] **Step 6: Commit**

```bash
git add app.py
git commit -m "feat(tts): read-aloud button and player on the meeting tab"
```

---

### Task 6: Document it

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 1: Add a section after "Handing a meeting to Claude Code"**

Cover: why a second venv exists at all (3.9 vs 3.11+), why a subprocess rather
than VNVoiceClone's HTTP server (2.4 GB resident, orphan risk), the measured
2.7-3.7x realtime and what that means for a 6k-character summary, why only
`summary.md` is offered (the other artefacts are in the spoken language), why the
player sits outside the fragment, and the `venv-tts/` line for `.gitignore`.

- [ ] **Step 2: Add `venv-tts/` to `.gitignore`**

- [ ] **Step 3: Run the full suite once more**

Run: `./venv/bin/python -m pytest tests/ -q`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add CLAUDE.md .gitignore
git commit -m "docs: record why speech synthesis needs a venv of its own"
```

---

## Self-review

**Spec coverage.** Two virtualenvs joined by a subprocess → Task 1 and 3.
Endpoints → Task 4. Cache in the meeting folder → Task 3. Player outside the
fragment → Task 5. Cleaning and the CJK guard → Task 2. `setup.sh` → Task 1.
Tests → Tasks 2, 3, 4. Documentation → Task 6. Nothing in the spec is unclaimed.

**Placeholders.** None; every code step carries the code.

**Type consistency.** `speech_path`, `speech_meta_path`, `text_digest`,
`cached_speech`, `voice_available`, `synthesize`, `TTSError`, `VOICES`,
`DEFAULT_VOICE` are defined in Tasks 2–3 and used under those exact names in
Tasks 4–5. The worker's stdout contract (`chunk`/`of`/`done`/`error`) is written
in Task 1 and parsed in Task 3.

One risk carried knowingly: `st.audio` inside `run_every` fragments is avoided by
construction rather than by measurement, so Task 5 Step 5 is a manual check
rather than a test.
