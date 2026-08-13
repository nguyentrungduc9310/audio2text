# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Local audio/video-to-text transcription tool using faster-whisper, with LLM-powered summarization and translation. Two-process architecture: a FastAPI backend (`server.py`) handles transcription + post-processing, and a Streamlit frontend (`app.py`) provides the web UI.

## Commands

```bash
# First-time setup (creates venv, installs deps, requires python3 + ffmpeg)
./setup.sh

# Run the app (starts both API server and Streamlit UI)
./start.sh

# Run components individually
source venv/bin/activate
uvicorn server:app --host 127.0.0.1 --port 8000    # API on :8000
streamlit run app.py --server.maxUploadSize=2048     # UI on :8501

# Pull LLM model for summarize/translate (requires Ollama)
ollama pull qwen3.5:4b    # 8GB RAM
ollama pull qwen3.5:9b    # 16GB+ RAM, better quality
```

## Architecture

**Backend (`server.py`)** — FastAPI app exposing:
- `/health`, `/models` — status and whisper model list
- `POST /transcribe` — file upload transcription
- `/batch/upload`, `/batch/status/{id}`, `/batch/result/{id}`, `/batch/queue` — batch processing
- `GET /llm/status` — check LLM provider availability and models
- `POST /llm/configure` — configure LLM provider (Ollama model or API key/preset)
- `POST /summarize` — summarize text in original language
- `POST /translate` — translate text + segments (context-aware)
- `POST /process` — full pipeline: summarize → translate

**Frontend (`app.py`)** — Streamlit app with sidebar settings for whisper model, VAD filter, post-processing options (meeting context, summarize/translate toggles, target language, LLM provider selection, glossary).

- `POST /meeting/start`, `/meeting/stop`, `/meeting/auto` — meeting capture
- `GET /meeting/status`, `/meeting/list`, `/meeting/read` — capture state and results
- `POST /meeting/tts`, `GET /meeting/tts/status`, `/meeting/tts/audio` — reading
  a summary aloud

**`core/` module** — Utilities used by the server:
- `asr_backend.py` — `ASRBackend` ABC + `CT2Backend`/`MLXBackend`, model alias table, script-aware transcript joining
- `transcriber.py` — `Transcriber` class, whole-file transcription
- `model_manager.py` — singleton owning the active backend
- `glossary_repair.py` — snaps near-miss transcriptions back to glossary spellings
- `context_store.py` — one free-text note about the company and its projects,
  saved to `~/.audio2text/context.md` (`A2T_CONTEXT_PATH`). It reaches three
  places: Whisper's prompt (trimmed to 400 chars at a line break, since Whisper
  conditions on roughly its last 224 tokens and the glossary needs room too),
  the summariser, and the translator. The Whisper end matters most — a summary
  cannot recover a product name the recogniser never wrote down.
- `glossary_store.py` — the glossary, saved to `~/.audio2text/glossary.json`
  (`A2T_GLOSSARY_PATH`). It used to live in a text box that emptied on restart,
  so it was never filled in — and automatic capture, which never opens the
  sidebar, could not have used it at all. Proper nouns are what Whisper gets
  wrong most, and in a company the same handful recurs every day.
- `tts.py` — the 3.9 side of the read-aloud voice: markdown cleaning, the
  not-Vietnamese guard, and the subprocess into `venv-tts`. The 3.12 side is
  `tts/worker.py`, outside the package on purpose.
- `video_utils.py` — `extract_audio()` via ffmpeg
- `subtitle.py` — `generate_srt()` for SRT subtitle format
- `queue_manager.py` — `QueueManager` for batch job tracking
- `llm_provider.py` — `LLMProvider` ABC + `LLMResponse` dataclass
- `ollama_provider.py` — `OllamaProvider` for local LLM via Ollama
- `api_provider.py` — `APIProvider` for cloud APIs (OpenAI/Claude/Gemini compatible)
- `claude_cli_provider.py` — `ClaudeCLIProvider`, an `LLMProvider` over `claude -p`
- `summarizer.py` — `Summarizer` with chunked summarization for long text
- `translator.py` — `Translator` with context-aware translation, glossary support, segment translation
- `meeting_recorder.py` — `MeetingRecorder`, `CallDetector`, track alignment and echo removal
- `meeting_pipeline.py` — `process_meeting()`: two tracks in, a readable folder out.
  Summarises in the language spoken, then translates that summary to
  `target_lang` (default `vi`), writing `summary.md` in the reader's language and
  `summary.original.md` beside it. Summarising straight across the language
  boundary loses detail, so the two steps stay separate. The folder is then
  renamed from `2026-07-30-1400` to `2026-07-30-1400-<slug-of-title>`; the slug
  drops diacritics because that name gets typed into a terminal.

## Key Details

- Python 3.9+, venv at `./venv/`
- A second venv at `./venv-tts/` (Python 3.12, built by `uv`) holds `vieneu` for
  the read-aloud voice — see "Reading a summary aloud"
- System dependency: `ffmpeg` (required for video file support)
- Optional dependencies: `ollama` (local LLM summarize/translate), `uv` and
  `libsndfile` (read-aloud voice)
- Supported whisper models: tiny, base, small, medium, large-v3, large-v3-turbo (default)
- Supported upload formats: mp3, wav, m4a (audio); mp4, mov, mkv, avi (video)
- `core/__init__.py` exports all core classes
- Tests in `tests/`, run with `./venv/bin/python -m pytest tests/ -q`

### ASR backends

Two interchangeable backends behind `core/asr_backend.py`:

- **MLX** (`mlx-whisper`) — Apple Silicon GPU. Auto-selected on arm64 macOS.
- **CTranslate2** (`faster-whisper`) — everywhere else, CPU-only on Mac since
  CTranslate2 has no Metal support.

`mlx-whisper` is installed via a platform marker in `requirements.txt`, so Docker
and Linux keep using CTranslate2 untouched. Override with `ASR_BACKEND=ct2|mlx`.
Other knobs: `ASR_COMPUTE_TYPE` (default `int8`), `ASR_CPU_THREADS`.

Measured on an M3 Pro against Japanese audio (CER after normalisation):

| Config | CER | Speed |
|---|---|---|
| `base` / CT2 | 7.7% | 18x realtime |
| `small` / CT2 | 2.9% | 6x realtime |
| `large-v3-turbo` / CT2 | 2.4% | 3x realtime |
| `large-v3-turbo` / MLX | 2.4% | 23x realtime |
| `large-v3` / MLX | 4.1% | 1.7x realtime |

Full `large-v3` is both slower and no more accurate than turbo — prefer turbo.

Backend differences worth knowing:

- CT2 streams segments as it decodes. `mlx_whisper.transcribe()` blocks until the
  whole file is done, so `MLXBackend` feeds it one silence-aligned window at a
  time (`plan_windows`, 120s target) and yields each window's segments as they
  land. Boundaries are placed at the midpoint of a detected silence and the
  windows tile the timeline, so nothing is cut mid-word or dropped. Verified
  byte-identical to a whole-file pass at 240s/120s/60s targets, and slightly
  faster. Audio with no pause longer than 500ms falls back to a single window —
  correct, but without live text.
- MLX progress comes from a `tqdm` hook inside mlx-whisper, scaled into each
  window's span.
- CT2 supports `hotwords`, re-applied every 30s window. MLX has no equivalent, so
  glossary terms only reach the opening window; `core/glossary_repair.py` cleans
  up the rest afterwards on both backends.

### Meeting capture

`./setup.sh` compiles `desktop/recorder/a2t-record.swift` with `swiftc`. It wraps
the CoreAudio process-tap API (macOS 14.2+), which records what comes out of the
speakers without a virtual driver like BlackHole. Three subcommands: `probe` and
`watch` report whether a call app is holding the microphone, `record` writes a
WAV until SIGTERM. Every line it prints is JSON.

`screencapture` cannot do this — the binary exposes only `captureMicrophone`.
Cmd+Shift+5 records the microphone, never system audio, on any macOS version.

A meeting is two simultaneous captures: the tap for the far side, `ffmpeg
-f avfoundation` for the microphone. The tap never hears the user, so without the
second track their own words are missing entirely. Two tracks also mean speaker
labels (`[Tôi]` / `[Họ]`) without a diarisation model.

Three problems that path creates, all handled in `core/meeting_recorder.py`:

- **Speaker bleed.** Without headphones the speakers feed the far side back into
  the microphone and every sentence lands on both tracks, half of it mislabelled.
  `drop_echo_segments` matches overlapping segments by text similarity and keeps
  the tap's copy. Measured on real audio: bleed scores 0.78-0.96, genuine
  exchanges 0.26-0.33; the threshold is 0.55.
- **Start skew.** ffmpeg takes ~3s to open the input device. Both captures stop
  together, so the difference in file duration *is* the lag — `alignment_offset`
  measures it per recording and `shift_segments` applies it. Resolve the mic
  index before spawning anything; doing it between the spawns adds 2s of skew.
- **Whisper's silence filler.** Trailing silence produces long runs of one
  character; `drop_degenerate_segments` removes them.

`CallDetector` starts recording after a call app holds the mic for 20s and stops
after 45s without it — thresholds that stop notification chimes triggering a
recording and a brief mute ending one. Tune with `A2T_CALL_START_AFTER` /
`A2T_CALL_STOP_AFTER`, disable with `A2T_AUTO_RECORD=0`, relocate output with
`A2T_MEETINGS_DIR` (default `~/Meetings`).

`--scope auto` (the default) taps only the app that currently holds the
microphone, and falls back to a global tap when nothing is on a call. Both
failure modes here have been seen for real:

- A **global** tap records everything. A browser playing a video in another
  window drowned out a test meeting completely; the transcript came back as
  somebody else's speech in the wrong language, and the summary faithfully
  described a meeting that never happened.
- A **process** tap snapshots the process list at start, so it would miss audio
  from a process that spawned later — which is why global was the first choice.

`auto` resolves this: recording starts *because* an app is holding the
microphone, so its processes already exist by then. The app is identified by
which bundle prefix owns a mic-holding process, then every process it owns is
tapped — the helper capturing the mic and the one playing the far side are
usually different. `A2T_CALL_BUNDLES` overrides the prefix list, and the
45-second silence warning remains the backstop.

After transcription and mixdown the raw WAVs are deleted: they run 777 MB per
hour of meeting against 34 MB for the m4a, and hold nothing the folder does not
already have. `A2T_KEEP_RAW_TRACKS=1` keeps them. They are never deleted when
the mixdown failed or nothing was recognised, since a retry would need them.

### Summarising with the Claude CLI

`ClaudeCLIProvider` shells out to `claude -p`, which bills the Claude
subscription rather than an API key. Four flags matter:

- `--setting-sources project`, run from an empty temp directory, keeps user
  settings unloaded so SessionStart hooks never fire. With hooks, a trivial
  summary took 27s and dragged ~27k tokens of unrelated instructions into
  context; without them, ~3s.
- `--system-prompt` replaces Claude Code's agent prompt rather than appending,
  dropping cached input from ~30k tokens to zero.
- `--strict-mcp-config` keeps MCP servers out.
- `--tools ""` offers no tools at all. `--disallowed-tools`, which this used
  before, only denies their *use* — the schemas still ship with every request.
  Measured: a 13-character prompt carried 11,536 tokens of tool definitions.

Streaming needs `--include-partial-messages` as well as `--verbose`. Without it
the CLI emits no `stream_event` lines at all — only the finished assistant
message and a `result` — so the streaming path returned an empty answer while
reporting success. The `result` line is now also kept as a fallback.

The two output modes also word failures differently, which `result_error_detail`
exists to paper over: blocking puts the reason in `result`, streaming leaves that
null and files it under `errors`. Reading only the first turned a recoverable
expired session into a dead end.

**Never use `--bare`.** It suppresses hooks too, but forces authentication
through `ANTHROPIC_API_KEY` and never reads the OAuth credentials — the API bill
this provider exists to avoid. `build_env()` strips `ANTHROPIC_API_KEY` for the
same reason.

### Asking follow-up questions cheaply

Claude's prompt cache is keyed on a prefix ending at a breakpoint, and the CLI
puts that breakpoint after the whole prompt. So appending a new question to the
same transcript reuses *nothing* — the meeting is re-read at full price every
time. Measured over three follow-ups on a 16k-token transcript:

| | cache created | cache read | per question |
|---|---:|---:|---:|
| resending the transcript | 19,072 | 11,647 | $0.14 |
| `--resume`, question only | 710 | 17,116 | $0.02 |

The 11,647 that *did* come back cached was the tool schemas, not the meeting.

So `/meeting/chat/stream` keeps one CLI session per meeting (`_chat_sessions` in
`server.py`). The first question sends the meeting with `keep_session=True`;
every follow-up sends only the question with `session_id=`. Observed prompt
lengths across four turns: 20,803 → 45 → 35 → 66 characters.

Three things keep that honest:

- **An empty `history` means start over.** It marks both a first question and
  the "Xoá hội thoại" button, and the model must forget when the user does.
- **`MAX_SESSION_TURNS = 20`.** The session grows by one exchange a turn and
  nothing prunes it, so it is rebuilt rather than left to trail forever.
- **`SessionExpired` is recoverable.** A session that vanished between questions
  is retried once with the full meeting — but only while nothing has reached the
  browser, since half a streamed answer cannot be taken back.

Only `claude-cli` does any of this. Ollama and the API providers still get the
whole meeting plus the last six turns, via `_chat_prompt`.

The picker beside the chat is a list, not a dropdown, and it lives in its own
`run_every=10` fragment. A `selectbox` filled once at page load never grew, so
the meeting that had just finished could not be chosen at all. Selecting from
inside a fragment needs `st.rerun(scope="app")` — the default fragment scope
redraws the list and leaves the answer pane showing the previous meeting.
`display_name()` turns `2026-08-03-0909-chinh-sua-giao-dien` into
`03/08 09:09 · chinh sua giao dien`: folder names are built to be typed at a
shell, which is not the same as being read in a list.

### Meeting kinds, and the shape of a summary

One format does not fit every meeting. Topics-decisions-action-items reads well
for a weekly sync and is useless as the input to a bug fix, because what a fix
needs is exactly what prose smooths over: which screen, what was expected, what
happened instead, how to reproduce it.

`core/meeting_kind.py` decides between `feedback`, `spec` and `general` before
summarising, and the kind picks the template. The decision is made by the model
from `sample()` — the first 6k characters plus the last 2k — because the opening
states the purpose and the wrap-up is where "so we'll fix X" lands. It costs one
short call, measured at 3.5-6.4s per meeting.

`guess_kind()` is the fallback for no LLM or an unparseable answer, and it is
deliberately biased towards `general`: a wrong `feedback` template invents
structure nobody discussed, while a general summary of a feedback meeting is
merely less useful. It needs three keyword hits, not one — on the five real
meetings tested it disagreed with the model on two, which is why it is only ever
a fallback.

The feedback template requires, per issue: screen, current behaviour, wanted
behaviour, repro steps, conditions, who raised it, severity, and whether a fix
was agreed. Every field that the meeting did not cover must be written as
"không rõ". That rule is the important one — an invented repro step sends the
agent to the wrong file, which is worse than admitting the meeting never said.
Verified on a real 2,467-character Japanese feedback meeting: 11 issues, each
field filled or explicitly 不明, plus a section listing what needs clarifying.

The kind is written to `meta.json` in the meeting folder, because nothing else in
there records it and the UI is drawn long after the pipeline has gone. Meetings
recorded before `meta.json` existed are classified lazily by `_known_kind()` when
the handoff button is pressed, and the answer is kept — re-running the whole
pipeline over an old meeting to learn its kind would be absurd.

`A2T`'s sidebar has an override (`meeting_kind`, default `auto`) for when the
model decides wrong.

### Handing a meeting to Claude Code

`POST /meeting/handoff` returns the whole meeting as one block and puts it on the
clipboard with `pbcopy` — server and browser are the same machine, so that is the
clipboard the user is about to paste from. The block leads with a task line that
depends on the kind: a feedback meeting is a work order, and saying so up front
is what turns a summary into something an agent acts on rather than merely reads.
When `pbcopy` is missing (a container), the text is still returned and the UI
shows it for manual copying rather than reporting failure.

`POST /meeting/open` reveals the folder in Finder. Both take a path from the
browser, so both go through `_meeting_dir()`, the same realpath guard as
`_meeting_documents()`.

### Reading a summary aloud

A summary runs six to fourteen thousand characters, which is five minutes of
reading for someone who has just spent an hour in the meeting. `🔊 Nghe` on the
meeting tab reads it out. The voice is VieNeu-TTS v3 Turbo through `vieneu`,
on-device and Apache 2.0 — the same engine as the sibling VNVoiceClone project.

**It needs a second virtualenv.** `vieneu` requires Python 3.11/3.12 and
`venv/` is 3.9.6, so `setup.sh` builds `venv-tts/` with `uv` (343 MB; the model
is another 435 MB in `~/.cache/huggingface`). Without `uv` the step is skipped
and the button reports that no voice is installed.

`tts/worker.py` therefore runs under a different interpreter than everything
else, and must not import from `core` — `core/__init__.py` pulls in
faster-whisper. It carries its own chunker for that reason and talks to
`core/tts.py` through argv and JSON on stdout, like
`desktop/recorder/a2t-record.swift`.

A subprocess rather than VNVoiceClone's HTTP backend: the model holds **2.4 GB
dirty** while resident (RSS reports 62 MB and is misleading), and this app sits
in the menu bar all day. Process exits, memory returns. Non-JSON stdout is
skipped, because the HF hub prints an unauthenticated-request warning on every
run.

Measured on an M3 Pro against a real 6 383-character summary:

| | compute | audio |
|---|---:|---:|
| one chunk at a time | 281s | 391s |
| `infer_batch`, groups of 4 | 237s | 391s |
| `infer_batch`, groups of 8 | **211s** | 391s |

Isolated, `infer_batch` looked 1.48x faster than sequential; across a whole
summary it is 1.33x. Bigger groups keep winning, but a group is a step the
progress bar cannot move inside — at eight it ticks three times in three and a
half minutes. Hence the elapsed clock beside the counter: without it a bar that
has not moved for eighty seconds reads as hung.

Synthesis is on demand only. Pre-generating during the pipeline would spend four
minutes of CPU on summaries nobody plays. The result is cached as
`summary.speech.m4a` beside `meeting.m4a`, keyed by the sha256 of `summary.md`
plus the voice, so editing the summary or changing voice regenerates and nothing
else does. One job runs at a time; a second meeting is refused, not queued.

**Only `summary.md` is offered.** `transcript.txt` and `summary.original.md` are
in whatever language was spoken — Japanese, for these meetings — and this is a
Vietnamese voice. `unreadable_reason()` refuses anything more than 15% CJK
rather than producing six minutes of noise, which matters because `target_lang`
is a sidebar setting and `ja` is one of its options.

Every line of the cleaned text ends with a full stop, not just headings. The
chunker packs short lines together with a space, so `**【Báo cáo Sales】**` was
being read straight into the bullet beneath it.

**The whole strip is one `run_every=2` fragment, and it must never call
`st.rerun(scope="app")`.** The first design split it in two — a polling fragment
for the bar, the player drawn by the main script, with the fragment calling
`st.rerun(scope="app")` to hand over. It froze on the first real use: the bar sat
at "0/?" forever while the API had long since finished.

`ScriptRequests.request_rerun` coalesces a pending rerun with the next one to
arrive, and an app-scoped rerun is expressed as an *empty* `fragment_id_queue`:

```python
if new_data.fragment_id:
    fragment_id_queue = [*self._rerun_data.fragment_id_queue]
    if new_data.fragment_id not in fragment_id_queue:
        fragment_id_queue.append(new_data.fragment_id)
```

So the next auto-rerun tick appends its own id to that empty queue and the
full-app rerun becomes a fragment-only rerun. This tab has two other timers
(`meeting_panel` at 3s, `meeting_list_panel` at 5s), so the window is never
missed. The main script never ran again, the player was never drawn, and the
progress fragment stopped with the last bar left on screen.

The meeting picker in the Ask tab gets away with the same call because a *click*
triggers it: the rerun is requested and consumed immediately, with no auto-tick
in between. An automatic tick competes continuously and loses.

So the fragment now polls, and draws either the bar or `st.audio` itself. It
also picks up a newly chosen meeting from `st.session_state` on its own, which
means nothing has to reach the main script at all. `st.audio` re-renders every
two seconds with byte-identical data, so Streamlit hands the browser the same
media URL and leaves the playing element alone.

### macOS app bundle

`./desktop/build_app.sh --install` builds `Audio2Text.app` into `dist/` and copies
it to `~/Applications`. The bundle is a wrapper, not a distribution: an icon, an
`Info.plist`, and `desktop/menubar/a2t-menubar.swift` compiled to 420 KB, which
runs `desktop/launcher.py` out of `./venv`. Nothing else is copied in, so it
always runs the current checkout; moving the project directory means rebuilding,
since the path is baked into `A2TProjectDirectory` in the plist. Requires
`pywebview` and `swiftc`.

**The executable has to be a compiled binary.** It was a shell script until the
status item turned out never to be drawn — see below — so `build_app.sh` now fails
rather than building an app whose menu bar silently does not exist.

The app is three processes and a status item:

```
Audio2Text.app/Contents/MacOS/Audio2Text     a2t-menubar, compiled Swift
  ├─ NSStatusItem 🎙  state, Ghi ngay/Dừng, Tự động ghi, Mở thư mục,
  │                   Mở biên bản vừa xong, Mở cửa sổ, Tự khởi động, Thoát
  └─ venv/bin/python desktop/launcher.py --external-menu-bar [--background]
        ├─ uvicorn server:app          (a child, its own session)
        ├─ streamlit run app.py        (a child, its own session)
        └─ the WebKit window, hidden until asked for
```

The two halves meet at `~/.audio2text/session.json`, written once both servers
answer and removed on the way out: the API URL, because the launcher picks its
ports at random to stay clear of `./start.sh`; a control port and token; and the
child pids, so the menu bar can still clean up if the launcher is killed outright
rather than asked to quit.

`Mở cửa sổ` and Quit go over that control socket — **not** a signal. The
launcher's main thread sits inside `NSApp.run()` and never executes Python
bytecode, so `SIGTERM` is never processed; and killing it outright cannot reach
uvicorn and streamlit, which are spawned into their own sessions. `quit` is
answered before it is acted on, because the socket dies with the process. The
token is checked with `compare_digest` and the session file is mode 600: any other
account on the machine can reach a loopback port, and `quit` ends a recording.

If `a2t-menubar` dies, `_watch_parent` notices the parent become 1 and shows the
window, because the alternative is a running app with no icon, no window and no
Dock icon.

`desktop/menubar.py` is the same menu in Python, and now only reachable by running
`desktop/launcher.py` from a terminal, where status items do get drawn. That path
is how the feature was developed, and is the reason it was believed to work.

#### The status item the system will not draw

`install()` succeeds, `NSStatusItem.isVisible()` answers true, the item has an
`NSStatusBarWindow` and a 39×22 button carrying `🎙` — and the menu bar stays
exactly as it was. Nothing is logged, because nothing failed.

The window server never draws it. Measured by counting on-screen windows in the
menu bar layer (25) before and after, which is the only check that matches what
a person can see:

| how the same code is launched | item drawn |
|---|---|
| `venv/bin/python desktop/launcher.py` from a terminal | **yes**, 12 → 13 |
| from `Audio2Text.app` | no, 12 → 12 |
| from a four-key `Info.plist` bundle, unsigned | no |
| from a bundle whose executable is a **compiled Swift binary** | **yes**, 12 → 13 |

So it is not the notch, not menu bar space, not `LSUIElement`, not the ad-hoc
signature, not `_adopt_bundle_identity()`, and not `arch -arm64`. It is the same
root cause as the notification story below: the bundle's executable is a shell
script that hands off to `venv/bin/python`, so the running process image is
Apple's `Python.app`. LaunchServices registered `com.climbfactory.audio2text`
while the item is attributed to `com.apple.python3`, and the system quietly
declines to draw an item for a client whose identity does not match the app that
was launched. Run the identical code from a terminal, where the two agree, and
the icon appears at once — which is how the feature came to be believed working.

The fix is the last row of that table: `a2t-menubar.swift`, compiled into the
bundle, owns the status item. Freezing the launcher with py2app or PyInstaller
would have worked too and would also unlock banner notifications, but it replaces
the build rather than adding 400 lines to it, and `swiftc` is already a
dependency.

The Python path is still guarded, because it is still reachable and it still
fails the same way when run from a bundle: `menu_bar_item_count()` and
`menu_bar_is_drawn()` verify the item two seconds after creating it, so
`_menu_bar["installed"]` means *drawn*, not *created*. That matters beyond
honesty — hide-on-close is guarded by that flag, and hiding the window on the
strength of an icon that was never drawn leaves a running app that cannot be
reached. On a two-display machine the count rises by two, which is why the check
asks whether it rose rather than by how much.

#### Closing the window, and starting without one

**Closing the window hides it; the app keeps running.** It quit for a while
instead, because the first version hid the window and left capture running with
nothing on screen to say so, which reads as an app ignoring its own close button
and was reported as a bug twice in two days. What made that reading inevitable
was the app opening *as a window*: close it and quit is the only reasonable
meaning. So the window is no longer the app —

- the login item passes `--args --background`, and a launch at login opens no
  window at all, so a meeting the next morning is recorded without anybody
  leaving a window open overnight;
- the Dock icon follows the window rather than the app (`_WindowHandle`), so
  while nothing is on screen there is nothing to click but the menu bar;
- the first close ever says where the window went, once, recorded in
  `~/.audio2text/window-close-notice-seen`.

Everything above is guarded by the menu bar actually being drawn. Where it is
not — which today is every launch from the bundle — the close quits and the
window is shown even when `--background` asked for none.

`--background` has to survive two hand-offs: `build_app.sh` writes `"$@"` into
the bundle's launcher script, and `_native_arch_command()` carries `sys.argv[1:]`
through the Rosetta re-exec. Environment variables would not do the job, because
`open` starts the bundle in a fresh LaunchServices context.

The Dock icon is managed at runtime, not by the plist: `LSUIElement` does *not*
keep the app out of the Dock, because pywebview runs `app.setActivationPolicy_(0)`
at import. Accessory policy has no Dock icon **and no menu bar** — and the menu
bar is where the Edit menu lives, which is what carries Cmd+C into the web view —
so the policy follows the window instead of being set once.

**The launcher's own output goes to `launcher.log`.** It used to go nowhere: a
bundle launch has no terminal, so `menu bar unavailable: ...` was printed into a
void every time. A deleted method left one call behind in `refresh_`, which made
`install()` raise on every launch from 3 August, and the status item simply
stopped existing for ten days with no trace of why. `should_capture_output()`
leaves a real terminal alone so a developer still sees what they ran, and
`tests/test_menubar.py` now calls `install()` for real — one assertion that
would have caught it.

`SIGTERM` does not stop the app. The handler is registered, but the main thread
sits inside `NSApp.run()` and never executes Python bytecode, so the signal is
never processed. Quit from the menu, or send the Apple event the Dock sends.

**`MenuController` is the `NSApplication` delegate, and answers termination
itself.** This is what keeps Quit working while the close button is being
cancelled: pywebview answers `applicationShouldTerminate_` by asking every window
whether it may close, and the `closing` handler says no — which refused Dock >
Quit and Cmd+Q as well, leaving no way to quit at all. Closing a window and
quitting the app are different questions, so they get different answers. The
override also runs `shutdown()` on the way out, and an orphaned uvicorn holding a
port is a worse failure than a redundant delegate. It also has to reimplement
`applicationSupportsSecureRestorableState_`, which pywebview's delegate provided.
Verified by sending the same Apple event the Dock sends: all three processes gone
in 3s.

Two things about `desktop/menubar.py` that cost time:

- `webview.start(func, args)` runs the callback on a **worker thread**, and
  `NSStatusBar` is main-thread only. Built anywhere else it silently produces no
  icon — no error, just nothing. The install is dispatched through
  `NSOperationQueue.mainQueue()`.
- PyObjC turns every method on an `NSObject` subclass into a selector, so a
  two-argument helper named `addItem` fails to build the class at all. Helpers
  that are not selectors need `@objc.python_method`.

`desktop/launcher.py` picks free ports (so it never collides with `./start.sh` or
the container), starts the API and Streamlit as children, waits for both, and
shows the UI in a WebKit window unless `--background` asked it not to. Quitting
kills the children, and so does closing the window when there is no menu bar to
put the app behind. Output goes to
`~/Library/Logs/Audio2Text/{launcher,api,ui}.log`; startup failures surface as a
dialog with the log tail rather than a silent exit.

**Downloads need turning on.** pywebview defaults `ALLOW_DOWNLOADS` to `False`,
and WKWebView then treats a download link as ordinary navigation: the "Tải về"
button displayed the file in the window instead of saving it, and with no
declared charset WebKit guessed the encoding and mangled every Vietnamese
accent. `launcher.py` sets the flag before `create_window`.

**A finished meeting is announced by the menu bar, not by a banner.** Three
attempts failed, each for a different reason, and the third is not fixable here:

- `osascript` notifications belong to Script Editor, so clicking one opened
  Script Editor.
- Posted from Python they belong to `com.apple.python3`. CPython's framework
  build re-execs itself into `Python3.framework/.../Resources/Python.app` —
  `_NSGetExecutablePath` confirms it — so the process image is Python's no
  matter what the bundle says. Overriding `CFBundleIdentifier` changes
  `NSBundle.bundleIdentifier()` but not what notificationd sees.
- Posted from a Swift helper copied inside the bundle, `UNUserNotificationCenter`
  returns `UNErrorDomain error 1` (not allowed) and the legacy API delivers
  nothing at all. `~/Library/Preferences/com.apple.ncprefs.plist` lists no client
  for either bundle: the app has never held notification permission, so what the
  user saw was macOS asking on "Python"'s behalf. Clicking the body of a
  permission prompt does nothing, which is exactly what was reported.

So `status_icon` turns `✅` and a hidden menu item appears naming the meeting;
clicking it opens the folder and marks it seen (`unopened_meeting`).

Half of that third bullet has since been undone: the bundle's executable *is* a
compiled binary now, so a notification posted from `a2t-menubar` would carry the
app's own identity rather than Python's. Whether the permission prompt then works
has not been tested, and a real signing identity may still be the missing half.
Nothing in the app posts banners today.

Two things the bundle has to work around:

- **Architecture.** This was acute while the executable was a shell script: with
  no Mach-O header to inspect, LaunchServices could start the app under Rosetta,
  and while the system Python is universal, the venv's wheels are arm64-only, so
  the first `import pydantic_core` died on a dlopen mismatch. The executable is
  now a native binary and LaunchServices can read it, but `LSArchitecturePriority`
  and the `sysctl.proc_translated` re-exec in `launcher.py` both stay as
  backstops. `_native_arch_command()` carries `sys.argv[1:]` through that re-exec,
  which it did not, so a login launch used to lose `--background`.
- **Bundle identity.** `a2t-menubar` has its own, being a real executable inside
  the bundle — which is the whole reason the status item now appears. The window
  does not: it belongs to `launcher.py`, running under `venv/bin/python` from
  outside the bundle, so AppKit resolves *its* main bundle to the Python
  framework. `_adopt_bundle_identity()` sets the Dock icon and `CFBundleName` by
  hand for that process. The process name in Activity Monitor still reads
  "Python"; fixing that properly
  needs the interpreter inside the bundle (py2app/PyInstaller).

### Things that were tried and removed

- **Audio pre-chunking** (`core/chunker.py`, deleted). Splitting into 10-minute
  MP3 chunks with 30s overlap duplicated ~30s of speech at every seam, emitted
  timestamps that ran backwards (breaking SRT), re-encoded audio lossily before
  ASR, and ran 15% slower. Both backends handle long files natively.
- **`cpu_threads = os.cpu_count()`**. On big.LITTLE Apple Silicon this is 2.4x
  *slower* than using performance cores only; see `_default_cpu_threads`.
- **`models/*.pt`**. OpenAI-whisper checkpoints, never read — faster-whisper
  loads CTranslate2 models from the HuggingFace cache.

## Post-Processing Pipeline

```
Audio → Whisper → Text [original language]
                    ↓
              LLM Summarize → Summary [original language]
                    ↓
              LLM Translate → Summary [target language]
                               + Full text [target language]
                               + Segments [target language] → SRT
```

- Meeting context types: general, technical, sales, medical, legal — the *domain*,
  which decides how terms are translated
- Meeting kinds: feedback, spec, general — the *format*, detected per meeting;
  see "Meeting kinds, and the shape of a summary"
- Target languages: Vietnamese (default), English, Chinese, Japanese, Korean, French, German, Spanish, Thai
- Glossary support: user-provided term mappings for domain-specific translation
- LLM providers: Ollama (local, default qwen3.5:4b) or API (OpenAI/Claude/Gemini)
