# Reading a summary aloud

A meeting summary runs six to fourteen thousand characters. Reading one costs
five minutes of undivided attention, which is exactly what the person who just
sat through the meeting does not have. Give the meeting tab a play button.

## What was verified before designing

Every number below was measured on the target machine (M3 Pro, macOS 26.5.1)
against a real meeting folder, `~/Meetings/2026-08-10-0801-hop-bao-cao-tuan-sales-cs-tien-do-khach-hang`:

| Question | Result |
|---|---|
| Can `vieneu` run here at all? | Yes — VNVoiceClone's backend answered `/health` in 8s, 10 preset voices |
| How fast does it synthesise? | 2.7–3.7× realtime; 193 chars → 11.4s audio in 4.1s compute |
| So what does a whole summary cost? | 6 383 chars → **~136s compute**, ~6.3 minutes of audio |
| What does the model cost in RAM? | **2.4 GB dirty** (ONNX arena). RSS reports 62 MB and is misleading |
| Can it be installed alongside audio2text? | **No.** `venv/` is Python 3.9.6; `vieneu` needs 3.11/3.12 |
| How big is the install? | 366 MB venv + 435 MB model, already in `~/.cache/huggingface` |
| Does raw markdown break it? | No, but `##`, `**` and `【】` are still voiced — cleaning is required |
| What language are the meeting files in? | `transcript.txt` and `summary.original.md` are **Japanese**; only `summary.md` is Vietnamese |

Two of these decided the design outright. The Python version mismatch makes a
separate process mandatory rather than a preference. The 2.4 GB resident cost
makes a long-lived server the wrong shape, because this app sits in the menu bar
all day.

The language finding sets the scope: `vieneu` is a Vietnamese TTS, so the only
artefact worth reading is `summary.md`. Offering to read the Japanese transcript
would produce six minutes of noise.

## Design

### Two virtual environments, joined by a subprocess

```
venv/ (Python 3.9)                      venv-tts/ (Python 3.12, uv)
server.py                               tts/worker.py
  └─ core/tts.py ──── spawn ──────────▶   └─ vieneu → WAV
       ├─ clean markdown                       stdout: {"chunk": 3, "of": 21}
       ├─ read progress from stdout
       └─ ffmpeg WAV → m4a → cache
```

`tts/worker.py` lives outside the `core` package on purpose. `import core.tts_worker`
would execute `core/__init__.py`, which imports `faster_whisper` and everything
else that does not exist in the 3.12 environment. It carries its own ~15-line
chunker instead of importing `core/text_splitter.py` for the same reason. The
precedent is `desktop/recorder/a2t-record.swift`: a separate world, spoken to
through a process boundary and JSON on stdout.

A subprocess rather than VNVoiceClone's HTTP server: no port to allocate, no
orphan to reap, and the 2.4 GB goes back to the system the moment the process
exits.

### Endpoints

| Endpoint | Does |
|---|---|
| `POST /meeting/tts` | start synthesis, return immediately |
| `GET /meeting/tts/status` | `{state, done, total, error}` |
| `GET /meeting/tts/audio` | the m4a |

All three resolve the folder through `_meeting_dir()`, the realpath guard already
used by `/meeting/open` and `/meeting/handoff`.

Job state is a module-level dict behind a lock, like `_chat_sessions`. Exactly one
job runs at a time — a second concurrent model load would mean 4.8 GB.

### Cache

`summary.speech.m4a` in the meeting folder, beside `meeting.m4a`, with
`summary.speech.json` recording the sha256 of the text that produced it and the
voice used. Editing `summary.md` or picking a different voice invalidates it;
nothing else does. 3 MB per meeting, against 26 MB for the recording it sits next
to.

Synthesis is on demand only. Generating for every meeting would spend two minutes
of CPU on summaries nobody plays.

### The player must live outside the fragment

This is the part most likely to break. `meeting_list_panel` is
`@st.fragment(run_every=5)`. An `st.audio` inside it is rebuilt every five
seconds, so playback dies a few seconds in.

```
[Player area]           ← outside the fragment, survives every refresh
─────────────────
[Meeting list]          ← @st.fragment(run_every=5), unchanged
   └ 🔊 Nghe  →  session_state + st.rerun(scope="app")
```

The same `st.rerun(scope="app")` that the meeting picker already needs, for the
same reason: a default-scope rerun redraws the fragment and leaves the outer page
showing the previous state.

While synthesis runs, a small `run_every=2` fragment draws a progress bar from
the worker's chunk count. When the job finishes it calls `st.rerun(scope="app")`
and renders nothing further; the player is drawn by the outer page.

`🔊 Nghe` appears only on the "Tóm tắt" view. The voice is a sidebar selectbox
over the 10 presets, defaulting to Ngọc Lan, and is not persisted across
restarts — unlike the glossary, a wrong voice costs one click to fix.

### Cleaning, and a guard

Markdown markers are stripped: `##`, `**`, list bullets, `【】`, `→`, `↔`, link
syntax. Headings gain a full stop so the voice pauses at them.

If more than 15% of the characters are CJK, synthesis is refused with a reason
rather than attempted. `target_lang` is a sidebar setting; anyone who sets it to
`ja` would otherwise get six minutes of a Vietnamese voice failing at Japanese.

### Setup

`setup.sh` gains a step: `uv venv --python 3.12 venv-tts` and the two packages.
Without `uv` it prints instructions and moves on — audio2text keeps working and
the button reports that no voice is installed. `libsndfile` is checked the way
`ffmpeg` already is.

### Tests

`tests/test_tts.py` covers the markdown cleaner, the CJK guard, cache
invalidation on changed text and changed voice, and the worker command line with
`subprocess` mocked. The model is never loaded in pytest; VNVoiceClone's own
suite uses a fake engine for the same reason.

## What this does not do

No streaming playback, no voice cloning, no reading the transcript or the
Japanese summary, no pre-generation during the pipeline. Each was considered and
dropped: streaming needs a progressive-MP3 endpoint whose seek and pause
behaviour is hard to test, and the rest are answers to questions nobody asked.
