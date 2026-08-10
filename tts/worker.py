"""Vietnamese speech synthesis, run under venv-tts (Python 3.12).

Kept outside the ``core`` package deliberately: importing anything from there
executes ``core/__init__.py``, which needs faster-whisper and the rest of the 3.9
environment. This file talks to its caller through argv and JSON on stdout, the
same arrangement as desktop/recorder/a2t-record.swift.
"""

import argparse
import json
import re
import sys

# vieneu chunks internally at 384 chars. We chunk first anyway, so that progress
# can be reported — a six-minute summary is otherwise five silent minutes with
# nothing on screen.
MAX_CHARS = 350

# Measured end to end on a 6 383-character summary (M3 Pro): 281s one chunk at a
# time, 237s in groups of four, 211s in groups of eight. Bigger groups keep
# winning, but each one is a step the progress bar cannot move inside — at eight
# it ticks three times in three and a half minutes, which is why the UI shows an
# elapsed clock beside it.
BATCH_SIZE = 8

_SENTENCE_END = re.compile(r"(?<=[.!?…:])\s+|\n+")


def split_text(text, max_chars=MAX_CHARS):
    """Sentence-aware chunks, greedily packed up to max_chars."""
    pieces = []
    for sentence in _SENTENCE_END.split((text or "").strip()):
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
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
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
    done = 0
    for start in range(0, len(chunks), max(1, args.batch_size)):
        group = chunks[start:start + max(1, args.batch_size)]
        for audio in tts.infer_batch(group, voice=args.voice):
            parts.append(np.asarray(audio, dtype="float32"))
            parts.append(gap)
        done += len(group)
        emit({"chunk": done, "of": len(chunks)})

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
