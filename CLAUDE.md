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

**`core/` module** — Utilities used by the server:
- `asr_backend.py` — `ASRBackend` ABC + `CT2Backend`/`MLXBackend`, model alias table, script-aware transcript joining
- `transcriber.py` — `Transcriber` class, whole-file transcription
- `model_manager.py` — singleton owning the active backend
- `glossary_repair.py` — snaps near-miss transcriptions back to glossary spellings
- `video_utils.py` — `extract_audio()` via ffmpeg
- `subtitle.py` — `generate_srt()` for SRT subtitle format
- `queue_manager.py` — `QueueManager` for batch job tracking
- `llm_provider.py` — `LLMProvider` ABC + `LLMResponse` dataclass
- `ollama_provider.py` — `OllamaProvider` for local LLM via Ollama
- `api_provider.py` — `APIProvider` for cloud APIs (OpenAI/Claude/Gemini compatible)
- `summarizer.py` — `Summarizer` with chunked summarization for long text
- `translator.py` — `Translator` with context-aware translation, glossary support, segment translation

## Key Details

- Python 3.9+, venv at `./venv/`
- System dependency: `ffmpeg` (required for video file support)
- Optional dependency: `ollama` (for local LLM summarize/translate)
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

### macOS app bundle

`./desktop/build_app.sh --install` builds `Audio2Text.app` into `dist/` and copies
it to `~/Applications`. The bundle is a wrapper, not a distribution: it holds an
icon, an `Info.plist` and a launcher that runs `desktop/launcher.py` out of
`./venv`, so it stays a few hundred KB and always runs the current checkout.
Moving the project directory means rebuilding. Requires `pywebview`.

`desktop/launcher.py` picks free ports (so it never collides with `./start.sh` or
the container), starts the API and Streamlit as children, waits for both, and
shows the UI in a WebKit window. Closing the window kills the children. Server
output goes to `~/Library/Logs/Audio2Text/{api,ui}.log`; startup failures surface
as a dialog with the log tail rather than a silent exit.

Two things the bundle has to work around:

- **Architecture.** A shell-script executable has no Mach-O header, so
  LaunchServices may start the app under Rosetta. The system Python is universal
  and starts fine, but the venv's wheels are arm64-only and the first
  `import pydantic_core` dies on a dlopen mismatch. Fixed by pinning
  `LSArchitecturePriority` and `arch -arm64` in the launcher, with a
  `sysctl.proc_translated` re-exec in `launcher.py` as a backstop.
- **Bundle identity.** The launcher hands off to `venv/bin/python`, which lives
  outside the bundle, so AppKit resolves the main bundle to the Python framework.
  `_adopt_bundle_identity()` sets the Dock icon and `CFBundleName` by hand. The
  process name in Activity Monitor still reads "Python"; fixing that properly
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

- Meeting context types: general, technical, sales, medical, legal
- Target languages: Vietnamese (default), English, Chinese, Japanese, Korean, French, German, Spanish, Thai
- Glossary support: user-provided term mappings for domain-specific translation
- LLM providers: Ollama (local, default qwen3.5:4b) or API (OpenAI/Claude/Gemini)
