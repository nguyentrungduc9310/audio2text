from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import List, Optional, Dict
import os
import json
import logging
import queue as queue_mod
import subprocess
import time
import threading

logging.basicConfig(level=logging.INFO)

from core.transcriber import Transcriber
from core.asr_backend import DEFAULT_MODEL, MODEL_ALIASES
from core.video_utils import extract_audio
from core.subtitle import generate_srt
from core.queue_manager import QueueManager, JobStatus
from core.ollama_provider import OllamaProvider
from core.api_provider import APIProvider
from core.claude_cli_provider import ClaudeCLIProvider, SessionExpired
from core.summarizer import Summarizer
from core.translator import Translator as LLMTranslator
from core.temp_manager import cleanup_temp_dir, make_temp_file, cleanup_stale_files
from core.meeting_recorder import CallDetector, MeetingRecorder
from core.meeting_pipeline import process_meeting, read_meta, write_meta
from core import meeting_kind as meeting_kinds
from core import glossary_store
from core import context_store
from core import tts

app = FastAPI()


def _periodic_cleanup(interval_seconds=600, max_age_seconds=3600):
    """Daemon thread: clean stale temp files every interval_seconds."""
    import time
    while True:
        time.sleep(interval_seconds)
        try:
            cleanup_stale_files(max_age_seconds)
        except Exception:
            pass


@app.on_event("startup")
def startup_cleanup():
    cleanup_temp_dir()
    logging.info("Cleaned up temp directory")
    t = threading.Thread(target=_periodic_cleanup, daemon=True)
    t.start()
    logging.info("Started periodic temp cleanup thread (every 10 min)")

transcriber = Transcriber()

queue = QueueManager()

# LLM providers
ollama_provider = OllamaProvider()
api_provider = APIProvider()
claude_provider = ClaudeCLIProvider()


def _get_active_provider(preferred: str = None):
    if preferred == "claude" and claude_provider.is_available():
        return claude_provider
    if preferred == "ollama" and ollama_provider.is_available():
        return ollama_provider
    if preferred == "api" and api_provider.is_available():
        return api_provider
    # Fallback order is quality first at no extra cost: the Claude CLI runs on
    # the subscription that is already paid for, so it outranks a local model.
    if claude_provider.is_available():
        return claude_provider
    if ollama_provider.is_available():
        return ollama_provider
    if api_provider.is_available():
        return api_provider
    return None


# --- Pydantic models ---

class ConfigureRequest(BaseModel):
    provider: str = "ollama"  # "ollama", "api" or "claude"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: Optional[str] = None
    preset: Optional[str] = None  # "openai", "claude", "gemini"
    ollama_model: Optional[str] = None

class SummarizeRequest(BaseModel):
    text: str
    source_lang: Optional[str] = None
    llm_model: Optional[str] = None
    preferred_provider: Optional[str] = None

class TranslateRequest(BaseModel):
    text: str
    summary: Optional[str] = None
    segments: Optional[List[Dict]] = None
    source_lang: str = "en"
    target_lang: str = "vi"
    meeting_context: str = "general"
    glossary: Optional[Dict[str, str]] = None
    llm_model: Optional[str] = None
    preferred_provider: Optional[str] = None

class ProcessRequest(BaseModel):
    text: str
    segments: Optional[List[Dict]] = None
    source_lang: str = "en"
    target_lang: str = "vi"
    do_summarize: bool = True
    do_translate: bool = True
    meeting_context: str = "general"
    glossary: Optional[Dict[str, str]] = None
    llm_model: Optional[str] = None
    summarize_model: Optional[str] = None
    translate_model: Optional[str] = None
    preferred_provider: Optional[str] = None

SUPPORTED_MODELS = list(MODEL_ALIASES.keys())

VIDEO_SUFFIXES = ("mp4", "mov", "mkv", "avi")


def _parse_glossary(raw):
    """Accept the glossary as a JSON object string on the query string."""
    if not raw:
        return None

    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        logging.warning("Ignoring malformed glossary payload")
        return None

    if not isinstance(parsed, dict):
        return None

    return {str(k): str(v) for k, v in parsed.items()}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def models():

    return {
        "models": SUPPORTED_MODELS,
        "default": DEFAULT_MODEL,
        "backend": transcriber.backend_kind,
        "loaded": transcriber.manager.get_loaded(),
    }


@app.post("/transcribe")
def transcribe(
    file: UploadFile = File(...),
    model: str = DEFAULT_MODEL,
    vad_filter: bool = True,
    language: Optional[str] = None,
    glossary: Optional[str] = None
):
    suffix = file.filename.split(".")[-1]
    input_path = make_temp_file(suffix="." + suffix)
    audio_path = None

    try:
        with open(input_path, "wb") as f:
            f.write(file.file.read())

        if suffix.lower() in VIDEO_SUFFIXES:
            audio_path = make_temp_file(suffix=".wav")
            extract_audio(input_path, audio_path)
        else:
            audio_path = input_path

        text, segments, language = transcriber.transcribe(
            audio_path,
            model,
            vad_filter,
            language=language or None,
            glossary=_parse_glossary(glossary),
        )
        srt = generate_srt(segments)

        return {
            "text": text,
            "segments": segments,
            "srt": srt,
            "language": language
        }

    finally:
        if os.path.exists(input_path):
            os.remove(input_path)
        if audio_path and audio_path != input_path and os.path.exists(audio_path):
            os.remove(audio_path)


def _process_job(job_id, input_path, audio_path, model, vad_filter, language=None, glossary=None):

    try:

        # Start at 0: the first model load takes seconds and reporting 10% before
        # any audio is read just looks broken. `stage` carries what is happening.
        queue.update_status(
            job_id, JobStatus.PROCESSING, progress=0,
            stage="Loading model and reading audio",
        )

        started = []

        def on_progress(p):
            if not started:
                started.append(True)
                queue.update_status(job_id, JobStatus.PROCESSING,
                                    stage="Transcribing")

            queue.update_status(job_id, JobStatus.PROCESSING, progress=int(p * 95))

        def on_segment(seg):
            queue.add_segment(job_id, seg)

        text, segments, language = transcriber.transcribe(
            audio_path,
            model,
            vad_filter,
            on_progress=on_progress,
            on_segment=on_segment,
            language=language,
            glossary=glossary,
        )

        queue.update_status(job_id, JobStatus.PROCESSING, progress=97,
                            stage="Building subtitles")

        srt = generate_srt(segments)

        result = {
            "text": text,
            "segments": segments,
            "srt": srt,
            "language": language
        }

        queue.update_status(job_id, JobStatus.COMPLETED, progress=100,
                            result=result, stage="Done")

    except Exception as e:

        # Without this the traceback vanished and the UI could only say
        # "Unknown error" — the cause never reached a log or the screen.
        logging.exception("Job %s failed", job_id)

        detail = str(e).strip()

        queue.update_status(
            job_id,
            JobStatus.FAILED,
            error=f"{type(e).__name__}: {detail}" if detail else type(e).__name__,
            stage="Failed",
        )

    finally:

        if os.path.exists(input_path):
            os.remove(input_path)

        if audio_path != input_path and os.path.exists(audio_path):
            os.remove(audio_path)


@app.post("/batch/upload")
def batch_upload(
    files: List[UploadFile] = File(...),
    model: str = DEFAULT_MODEL,
    vad_filter: bool = True,
    language: Optional[str] = None,
    glossary: Optional[str] = None,
    background_tasks: BackgroundTasks = None
):
    job_ids = []
    pending_cleanup = []
    parsed_glossary = _parse_glossary(glossary)

    try:
        for file in files:
            suffix = file.filename.split(".")[-1]
            input_path = make_temp_file(suffix="." + suffix)
            audio_path = None

            with open(input_path, "wb") as f:
                f.write(file.file.read())

            pending_cleanup.append(input_path)

            if suffix.lower() in VIDEO_SUFFIXES:
                audio_path = make_temp_file(suffix=".wav")
                pending_cleanup.append(audio_path)
                extract_audio(input_path, audio_path)
            else:
                audio_path = input_path

            job_id = queue.create_job(file.filename, model)

            background_tasks.add_task(
                _process_job, job_id, input_path, audio_path, model, vad_filter,
                language or None, parsed_glossary
            )

            # Successfully handed off to background task, don't cleanup these files
            pending_cleanup = []

            job_ids.append(job_id)

    except Exception:
        for path in pending_cleanup:
            if os.path.exists(path):
                os.remove(path)
        raise

    return {"job_ids": job_ids}


@app.get("/batch/status/{job_id}")
def batch_status(job_id: str):

    job = queue.get_job(job_id)

    if not job:
        return {"error": "Job not found"}

    return {
        "id": job["id"],
        "filename": job["filename"],
        "status": job["status"],
        "progress": job["progress"],
        "stage": job.get("stage", ""),
        # The UI polls this endpoint, so a failure has to be reportable here —
        # omitting it left it showing "Unknown error" for every failed job.
        "error": job.get("error"),
        "segments": job.get("segments", []),
        "created_at": job["created_at"]
    }


@app.get("/batch/result/{job_id}")
def batch_result(job_id: str):

    job = queue.get_job(job_id)

    if not job:
        return {"error": "Job not found"}

    if job["status"] != JobStatus.COMPLETED:

        return {
            "status": job["status"],
            "progress": job["progress"],
            "error": job.get("error")
        }

    return {
        "status": job["status"],
        "result": job["result"]
    }


@app.get("/batch/queue")
def batch_queue():

    jobs = queue.list_jobs()

    return {
        "jobs": [
            {
                "id": j["id"],
                "filename": j["filename"],
                "status": j["status"],
                "progress": j["progress"],
                "created_at": j["created_at"]
            }
            for j in jobs
        ]
    }


# ================================
# LLM Endpoints
# ================================

@app.get("/llm/status")
def llm_status():
    ollama_available = ollama_provider.is_available()
    api_available = api_provider.is_available()

    ollama_models = ollama_provider.list_models() if ollama_available else []

    claude_available = claude_provider.is_available()

    return {
        "ollama": {
            "available": ollama_available,
            "models": ollama_models,
            "default_model": ollama_provider.default_model,
        },
        "api": {
            "available": api_available,
            "model": api_provider.model,
            "base_url": api_provider.base_url,
        },
        "claude": {
            "available": claude_available,
            "models": claude_provider.list_models(),
            "default_model": claude_provider.default_model,
            "binary": claude_provider.binary(),
        },
        "any_available": ollama_available or api_available or claude_available,
    }


@app.post("/llm/configure")
def llm_configure(req: ConfigureRequest):
    if req.provider == "api":
        api_provider.configure(
            api_key=req.api_key or "",
            base_url=req.base_url or "",
            model=req.model or "",
            preset=req.preset or "",
        )
        return {
            "status": "configured",
            "provider": "api",
            "available": api_provider.is_available(),
            "model": api_provider.model,
        }

    elif req.provider == "ollama":
        if req.ollama_model:
            ollama_provider.default_model = req.ollama_model
        return {
            "status": "configured",
            "provider": "ollama",
            "available": ollama_provider.is_available(),
            "default_model": ollama_provider.default_model,
        }

    elif req.provider == "claude":
        if req.model:
            claude_provider.default_model = req.model
        return {
            "status": "configured",
            "provider": "claude",
            "available": claude_provider.is_available(),
            "default_model": claude_provider.default_model,
        }

    return {"error": f"Unknown provider: {req.provider}"}


@app.post("/summarize")
def summarize(req: SummarizeRequest):
    provider = _get_active_provider(req.preferred_provider)
    if provider is None:
        return {"error": "No LLM provider available. Install Ollama or configure an API key."}

    try:
        s = Summarizer(provider)
        result = s.summarize(req.text, model=req.llm_model, source_lang=req.source_lang)
        return {
            "summary": result.text,
            "model": result.model,
            "provider": result.provider,
            "tokens_used": result.tokens_used,
        }
    except Exception as e:
        return {"error": str(e)}


@app.post("/translate")
def translate(req: TranslateRequest):
    provider = _get_active_provider(req.preferred_provider)
    if provider is None:
        return {"error": "No LLM provider available. Install Ollama or configure an API key."}

    try:
        t = LLMTranslator(provider)

        result = t.translate(
            text=req.text,
            source_lang=req.source_lang,
            target_lang=req.target_lang,
            meeting_context=req.meeting_context,
            glossary=req.glossary,
            model=req.llm_model,
        )

        translated_summary = None
        if req.summary:
            summary_resp = t.translate(
                text=req.summary,
                source_lang=req.source_lang,
                target_lang=req.target_lang,
                meeting_context=req.meeting_context,
                glossary=req.glossary,
                model=req.llm_model,
            )
            translated_summary = summary_resp.text

        translated_segments = None
        translated_srt = None
        if req.segments:
            translated_segments = t.translate_segments(
                segments=req.segments,
                source_lang=req.source_lang,
                target_lang=req.target_lang,
                meeting_context=req.meeting_context,
                glossary=req.glossary,
                model=req.llm_model,
            )
            translated_srt = generate_srt(translated_segments)

        return {
            "translated_text": result.text,
            "translated_summary": translated_summary,
            "translated_segments": translated_segments,
            "translated_srt": translated_srt,
            "model": result.model,
            "provider": result.provider,
            "tokens_used": result.tokens_used,
        }
    except Exception as e:
        return {"error": str(e)}


@app.post("/process")
def process(req: ProcessRequest):
    provider = _get_active_provider(req.preferred_provider)
    if provider is None:
        return {"error": "No LLM provider available. Install Ollama or configure an API key."}

    summarize_model = req.summarize_model or req.llm_model
    translate_model = req.translate_model or req.llm_model

    result = {}

    try:
        # Step 1: Summarize (in original language)
        if req.do_summarize:
            s = Summarizer(provider)
            summary_resp = s.summarize(req.text, model=summarize_model, source_lang=req.source_lang)
            result["summary"] = summary_resp.text

        # Step 2: Translate
        if req.do_translate:
            t = LLMTranslator(provider)

            # Translate full text
            text_resp = t.translate(
                text=req.text,
                source_lang=req.source_lang,
                target_lang=req.target_lang,
                meeting_context=req.meeting_context,
                glossary=req.glossary,
                model=translate_model,
            )
            result["translated_text"] = text_resp.text

            # Translate summary if we have one
            if req.do_summarize and "summary" in result:
                summary_tr = t.translate(
                    text=result["summary"],
                    source_lang=req.source_lang,
                    target_lang=req.target_lang,
                    meeting_context=req.meeting_context,
                    glossary=req.glossary,
                    model=translate_model,
                )
                result["translated_summary"] = summary_tr.text

            # Translate segments
            if req.segments:
                translated_segments = t.translate_segments(
                    segments=req.segments,
                    source_lang=req.source_lang,
                    target_lang=req.target_lang,
                    meeting_context=req.meeting_context,
                    glossary=req.glossary,
                    model=translate_model,
                )
                result["translated_segments"] = translated_segments
                result["translated_srt"] = generate_srt(translated_segments)

        result["summarize_model"] = summarize_model
        result["translate_model"] = translate_model
        result["provider"] = provider.provider_name()

    except Exception as e:
        return {"error": str(e)}

    return result


@app.post("/process/stream")
def process_stream(req: ProcessRequest):
    provider = _get_active_provider(req.preferred_provider)
    if provider is None:
        return {"error": "No LLM provider available. Install Ollama or configure an API key."}

    summarize_model = req.summarize_model or req.llm_model
    translate_model = req.translate_model or req.llm_model

    q = queue_mod.Queue()

    def _run():
        result = {}
        try:
            # Step 1: Summarize
            if req.do_summarize:
                q.put({"type": "step_start", "step": "summarize", "label": "Summarizing...", "model": summarize_model or "default"})
                s = Summarizer(provider)
                summary_resp = s.summarize(req.text, model=summarize_model, on_token=lambda t: q.put({"type": "token", "content": t}), source_lang=req.source_lang)
                result["summary"] = summary_resp.text
                q.put({"type": "step_done", "step": "summarize"})

            # Step 2: Translate full text
            if req.do_translate:
                t = LLMTranslator(provider)

                q.put({"type": "step_start", "step": "translate_text", "label": "Translating full text...", "model": translate_model or "default"})
                text_resp = t.translate(
                    text=req.text,
                    source_lang=req.source_lang,
                    target_lang=req.target_lang,
                    meeting_context=req.meeting_context,
                    glossary=req.glossary,
                    model=translate_model,
                    on_token=lambda t: q.put({"type": "token", "content": t}),
                )
                result["translated_text"] = text_resp.text
                q.put({"type": "step_done", "step": "translate_text"})

                # Translate summary if we have one
                if req.do_summarize and "summary" in result:
                    q.put({"type": "step_start", "step": "translate_summary", "label": "Translating summary...", "model": translate_model or "default"})
                    summary_tr = t.translate(
                        text=result["summary"],
                        source_lang=req.source_lang,
                        target_lang=req.target_lang,
                        meeting_context=req.meeting_context,
                        glossary=req.glossary,
                        model=translate_model,
                        on_token=lambda t: q.put({"type": "token", "content": t}),
                    )
                    result["translated_summary"] = summary_tr.text
                    q.put({"type": "step_done", "step": "translate_summary"})

                # Translate segments
                if req.segments:
                    q.put({"type": "step_start", "step": "translate_segments", "label": "Translating segments...", "model": translate_model or "default"})
                    translated_segments = t.translate_segments(
                        segments=req.segments,
                        source_lang=req.source_lang,
                        target_lang=req.target_lang,
                        meeting_context=req.meeting_context,
                        glossary=req.glossary,
                        model=translate_model,
                    )
                    result["translated_segments"] = translated_segments
                    result["translated_srt"] = generate_srt(translated_segments)
                    q.put({"type": "step_done", "step": "translate_segments"})

            result["summarize_model"] = summarize_model
            result["translate_model"] = translate_model
            result["provider"] = provider.provider_name()

            q.put({"type": "complete", "result": result})

        except Exception as e:
            q.put({"type": "error", "message": str(e)})

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    def event_generator():
        while True:
            try:
                event = q.get(timeout=600)
            except queue_mod.Empty:
                yield json.dumps({"type": "error", "message": "Processing timed out"}) + "\n"
                break
            yield json.dumps(event) + "\n"
            if event["type"] in ("complete", "error"):
                break

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


def _stream_from_queue(q):
    """Helper: yield NDJSON events from a queue until complete/error."""
    while True:
        try:
            event = q.get(timeout=600)
        except queue_mod.Empty:
            yield json.dumps({"type": "error", "message": "Processing timed out"}) + "\n"
            break
        yield json.dumps(event) + "\n"
        if event["type"] in ("complete", "error"):
            break


@app.post("/summarize/stream")
def summarize_stream(req: SummarizeRequest):
    provider = _get_active_provider(req.preferred_provider)
    if provider is None:
        return {"error": "No LLM provider available. Install Ollama or configure an API key."}

    model = req.llm_model
    q = queue_mod.Queue()

    def _run():
        try:
            q.put({"type": "step_start", "step": "summarize", "label": "Summarizing...", "model": model or "default"})
            s = Summarizer(provider)
            result = s.summarize(req.text, model=model, on_token=lambda t: q.put({"type": "token", "content": t}), source_lang=req.source_lang)
            q.put({"type": "step_done", "step": "summarize"})
            q.put({"type": "complete", "result": {
                "summary": result.text,
                "model": result.model,
                "provider": result.provider,
            }})
        except Exception as e:
            q.put({"type": "error", "message": str(e)})

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    return StreamingResponse(_stream_from_queue(q), media_type="application/x-ndjson")


@app.post("/translate/stream")
def translate_stream(req: TranslateRequest):
    provider = _get_active_provider(req.preferred_provider)
    if provider is None:
        return {"error": "No LLM provider available. Install Ollama or configure an API key."}

    model = req.llm_model
    q = queue_mod.Queue()

    def _run():
        try:
            t = LLMTranslator(provider)
            result = {}

            # Sub-step 1: translate full text
            q.put({"type": "step_start", "step": "translate_text", "label": "Translating full text...", "model": model or "default"})
            text_resp = t.translate(
                text=req.text,
                source_lang=req.source_lang,
                target_lang=req.target_lang,
                meeting_context=req.meeting_context,
                glossary=req.glossary,
                model=model,
                on_token=lambda tk: q.put({"type": "token", "content": tk}),
            )
            result["translated_text"] = text_resp.text
            q.put({"type": "step_done", "step": "translate_text"})

            # Sub-step 2: translate summary if provided
            if req.summary:
                q.put({"type": "step_start", "step": "translate_summary", "label": "Translating summary...", "model": model or "default"})
                summary_resp = t.translate(
                    text=req.summary,
                    source_lang=req.source_lang,
                    target_lang=req.target_lang,
                    meeting_context=req.meeting_context,
                    glossary=req.glossary,
                    model=model,
                    on_token=lambda tk: q.put({"type": "token", "content": tk}),
                )
                result["translated_summary"] = summary_resp.text
                q.put({"type": "step_done", "step": "translate_summary"})

            # Sub-step 3: translate segments (no token streaming)
            if req.segments:
                q.put({"type": "step_start", "step": "translate_segments", "label": "Translating segments...", "model": model or "default"})
                translated_segments = t.translate_segments(
                    segments=req.segments,
                    source_lang=req.source_lang,
                    target_lang=req.target_lang,
                    meeting_context=req.meeting_context,
                    glossary=req.glossary,
                    model=model,
                )
                result["translated_segments"] = translated_segments
                result["translated_srt"] = generate_srt(translated_segments)
                q.put({"type": "step_done", "step": "translate_segments"})

            result["model"] = model
            result["provider"] = provider.provider_name()

            q.put({"type": "complete", "result": result})

        except Exception as e:
            q.put({"type": "error", "message": str(e)})

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    return StreamingResponse(_stream_from_queue(q), media_type="application/x-ndjson")


# --- meeting capture --------------------------------------------------------
#
# Recording a Teams call by hand costs six steps; this section removes four of
# them. A watcher thread notices the call starting, records both sides, and
# hands the result to the transcribe-and-summarise pipeline.

recorder = MeetingRecorder()

_meeting_lock = threading.Lock()
_meeting_state = {
    "recording": False,
    "auto": os.environ.get("A2T_AUTO_RECORD", "1") != "0",
    "directory": None,
    "started_at": None,
    "status": "idle",
    "last": None,
}


class MeetingStartRequest(BaseModel):
    model: str = DEFAULT_MODEL
    language: Optional[str] = None
    glossary: Optional[Dict[str, str]] = None
    preferred_provider: Optional[str] = None
    target_lang: Optional[str] = "vi"
    meeting_context: str = "general"
    # "auto" lets the model decide; the explicit kinds are the escape hatch for
    # when it decides wrong.
    meeting_kind: str = "auto"


_meeting_options = MeetingStartRequest()


def _set_state(**changes):
    with _meeting_lock:
        _meeting_state.update(changes)


def _begin_recording(trigger):
    """Start a recording. Returns the info dict, or raises."""
    info = recorder.start()
    _set_state(
        recording=True,
        directory=info["directory"],
        started_at=time.time(),
        status=f"đang ghi ({trigger})",
    )
    logging.info("Meeting recording started by %s: %s", trigger, info["directory"])
    return info


def _finish_recording(trigger):
    """Stop the recording and run the pipeline. Safe to call from any thread."""
    result = recorder.stop()
    _set_state(recording=False, status="đang xử lý")
    logging.info("Meeting recording stopped by %s after %.1fs", trigger, result["duration"])

    def _run():
        try:
            report = process_meeting(
                directory=result["directory"],
                them_path=result["them_path"],
                me_path=result["me_path"],
                transcriber=transcriber,
                provider=_get_active_provider(_meeting_options.preferred_provider),
                recorder=recorder,
                model=_meeting_options.model,
                language=_meeting_options.language,
                # Auto-capture never opens the sidebar, so fall back to the
                # glossary saved on disk rather than running without one.
                glossary=_meeting_options.glossary or glossary_store.load() or None,
                target_lang=_meeting_options.target_lang,
                meeting_context=_meeting_options.meeting_context,
                meeting_kind=_meeting_options.meeting_kind,
                context=context_store.load() or None,
                on_status=lambda message: _set_state(status=message),
            )
            _set_state(status="idle", last=report, directory=None)
        except Exception as e:
            logging.exception("Meeting pipeline failed")
            _set_state(status="idle", directory=None, last={
                "directory": result["directory"], "error": str(e),
            })

    threading.Thread(target=_run, daemon=True).start()
    return result


def _auto_watch(interval=5.0):
    """Poll for a call and drive the recorder without anyone pressing a button."""
    detector = CallDetector(
        start_after=float(os.environ.get("A2T_CALL_START_AFTER", "20")),
        stop_after=float(os.environ.get("A2T_CALL_STOP_AFTER", "45")),
    )
    while True:
        time.sleep(interval)
        if not _meeting_state["auto"]:
            continue
        try:
            state = recorder.probe()
            if not state.get("available"):
                continue

            decision = detector.update(bool(state.get("in_call")), time.monotonic())

            # A manual recording must not be stopped by the detector, and a
            # manual stop must not be undone by it either.
            if decision == "start" and not _meeting_state["recording"]:
                _begin_recording("tự động")
            elif decision == "stop" and _meeting_state["recording"]:
                _finish_recording("tự động")
        except Exception:
            logging.exception("Auto-record watcher error")


@app.on_event("startup")
def start_meeting_watcher():
    if not recorder.is_available():
        logging.info("Meeting capture unavailable: %s", recorder.unavailable_reason())
        return
    threading.Thread(target=_auto_watch, daemon=True).start()
    logging.info("Started meeting auto-record watcher")


@app.get("/meeting/status")
def meeting_status():
    with _meeting_lock:
        state = dict(_meeting_state)
    state["available"] = recorder.is_available()
    state["unavailable_reason"] = recorder.unavailable_reason()
    if state["recording"] and state["started_at"]:
        state["elapsed"] = time.time() - state["started_at"]
    call = recorder.probe()
    state["in_call"] = bool(call.get("in_call"))
    return state


@app.post("/meeting/start")
def meeting_start(req: MeetingStartRequest):
    global _meeting_options
    if _meeting_state["recording"]:
        return {"error": "a recording is already running"}
    try:
        _meeting_options = req
        return {"status": "recording", **_begin_recording("thủ công")}
    except Exception as e:
        return {"error": str(e)}


@app.post("/meeting/stop")
def meeting_stop():
    if not _meeting_state["recording"]:
        return {"error": "no recording is running"}
    try:
        result = _finish_recording("thủ công")
        return {"status": "processing", "directory": result["directory"],
                "duration": result["duration"]}
    except Exception as e:
        return {"error": str(e)}


@app.post("/meeting/auto")
def meeting_auto(enabled: bool = True):
    _set_state(auto=enabled)
    return {"auto": enabled}


@app.post("/meeting/options")
def meeting_options(req: MeetingStartRequest):
    """Store the settings an auto-started recording should use.

    Auto-capture has no dialog to read choices from, so without this it would
    always run on defaults while the sidebar said something else.
    """
    global _meeting_options
    if not _meeting_state["recording"]:
        _meeting_options = req
    return {"status": "stored", "target_lang": req.target_lang, "model": req.model}


@app.get("/meeting/list")
def meeting_list(limit: int = 20):
    """Recent meeting folders, newest first."""
    base = recorder.base_dir
    if not os.path.isdir(base):
        return {"meetings": []}

    entries = []
    for name in sorted(os.listdir(base), reverse=True)[:limit]:
        directory = os.path.join(base, name)
        if not os.path.isdir(directory):
            continue
        summary_path = os.path.join(directory, "summary.md")
        transcript_path = os.path.join(directory, "transcript.txt")
        entries.append({
            "name": name,
            "directory": directory,
            "has_summary": os.path.exists(summary_path),
            "has_transcript": os.path.exists(transcript_path),
            "has_original": os.path.exists(os.path.join(directory, "summary.original.md")),
            "kind": read_meta(directory).get("kind") or "",
            "modified": os.path.getmtime(directory),
        })
    return {"meetings": entries}


@app.get("/meeting/read")
def meeting_read(directory: str, what: str = "summary"):
    """Read one artefact back out of a meeting folder."""
    base = os.path.realpath(recorder.base_dir)
    target = os.path.realpath(directory)
    # Keep this endpoint from being turned into a file reader for the whole disk.
    if not (target == base or target.startswith(base + os.sep)):
        return {"error": "directory is outside the meetings folder"}

    filename = {"summary": "summary.md", "transcript": "transcript.txt",
                "srt": "transcript.srt", "original": "summary.original.md"}.get(what)
    if filename is None:
        return {"error": f"unknown artefact: {what}"}

    path = os.path.join(target, filename)
    if not os.path.exists(path):
        return {"error": f"{filename} not found"}
    with open(path, encoding="utf-8") as handle:
        return {"name": os.path.basename(target), "what": what, "content": handle.read()}


# --- persistent glossary ----------------------------------------------------


class GlossaryRequest(BaseModel):
    text: Optional[str] = None
    glossary: Optional[Dict[str, str]] = None


@app.get("/glossary")
def glossary_get():
    terms = glossary_store.load()
    return {"glossary": terms, "text": glossary_store.format_glossary(terms), "count": len(terms)}


@app.post("/glossary")
def glossary_save(req: GlossaryRequest):
    terms = req.glossary
    if terms is None:
        terms = glossary_store.parse_glossary(req.text or "")
    saved = glossary_store.save(terms)
    return {"status": "saved" if saved else "failed", "count": len(terms)}


# --- company context --------------------------------------------------------


class ContextRequest(BaseModel):
    text: str = ""


@app.get("/context")
def context_get():
    text = context_store.load()
    return {"text": text, "chars": len(text)}


@app.post("/context")
def context_save(req: ContextRequest):
    saved = context_store.save(req.text)
    return {"status": "saved" if saved else "failed", "chars": len(req.text or "")}


# --- asking about a meeting -------------------------------------------------


class MeetingChatRequest(BaseModel):
    directory: str
    question: str
    history: Optional[List[Dict[str, str]]] = None
    preferred_provider: Optional[str] = None


CHAT_SYSTEM = (
    "Bạn trả lời câu hỏi về một biên bản họp đã được ghi lại. "
    "Chỉ dựa vào biên bản; nếu biên bản không nói tới thì trả lời thẳng là "
    "không có trong biên bản, đừng suy diễn. Trả lời bằng tiếng Việt, ngắn gọn."
)


# One live claude session per meeting, so a follow-up question travels alone
# instead of dragging the whole transcript behind it. Capped because the session
# grows by one exchange a turn and nothing else ever prunes it.
MAX_SESSION_TURNS = 20

_chat_sessions: Dict[str, Dict] = {}
_chat_sessions_lock = threading.Lock()


def _chat_session(directory: str, fresh: bool) -> Optional[str]:
    """The session to continue for this meeting, or None to start over."""
    with _chat_sessions_lock:
        entry = _chat_sessions.get(directory)
        if fresh or not entry or entry["turns"] >= MAX_SESSION_TURNS:
            _chat_sessions.pop(directory, None)
            return None
        return entry["id"]


def _remember_chat_session(directory: str, session_id: str, continued: bool) -> None:
    with _chat_sessions_lock:
        previous = _chat_sessions.get(directory) if continued else None
        turns = previous["turns"] + 1 if previous else 1
        _chat_sessions[directory] = {"id": session_id, "turns": turns}


def _chat_prompt(documents: str, history, question: str) -> str:
    """Everything the model needs when it is not carrying the meeting already."""
    conversation = ""
    for turn in (history or [])[-6:]:
        who = "Người dùng" if turn.get("role") == "user" else "Bạn"
        conversation += f"{who}: {turn.get('content', '')}\n"

    return (
        context_store.summary_hint(context_store.load())
        + documents
        + "\n\n"
        + (f"=== HỎI ĐÁP TRƯỚC ĐÓ ===\n{conversation}\n" if conversation else "")
        + f"=== CÂU HỎI ===\n{question}"
    )


def _meeting_documents(directory: str) -> Optional[str]:
    """Read a meeting back for questioning, refusing anything outside the folder."""
    base = os.path.realpath(recorder.base_dir)
    target = os.path.realpath(directory)
    if not (target == base or target.startswith(base + os.sep)):
        return None

    parts = []
    for filename, label in (("summary.md", "TÓM TẮT"), ("transcript.txt", "BIÊN BẢN")):
        path = os.path.join(target, filename)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                parts.append(f"=== {label} ===\n{handle.read().strip()}")
    return "\n\n".join(parts) if parts else None


class MeetingFolderRequest(BaseModel):
    directory: str


def _meeting_dir(directory: str) -> Optional[str]:
    """Resolve a meeting folder, refusing anything outside the meetings base."""
    base = os.path.realpath(recorder.base_dir)
    target = os.path.realpath(directory)
    if not (target == base or target.startswith(base + os.sep)):
        return None
    return target if os.path.isdir(target) else None


@app.post("/meeting/open")
def meeting_open(req: MeetingFolderRequest):
    """Reveal a meeting folder in Finder."""
    target = _meeting_dir(req.directory)
    if target is None:
        return {"ok": False, "error": "không mở được thư mục này"}
    try:
        subprocess.run(["open", target], check=False)
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "directory": target}


def _known_kind(directory: str, documents: str) -> str:
    """This meeting's kind, working it out once if it was never recorded.

    Meetings from before kinds existed have no meta.json, and re-running the
    whole pipeline over them would be absurd. Classifying costs one short call,
    so it happens here — when the user actually asks for the handoff — and the
    answer is kept.
    """
    meta = read_meta(directory)
    if meta.get("kind"):
        return meta["kind"]

    kind = meeting_kinds.classify(_get_active_provider(), documents)
    write_meta(directory, dict(meta, kind=kind))
    return kind


def _handoff_text(directory: str) -> Optional[str]:
    """The whole meeting as one block, ready to paste into a coding agent.

    The task line comes first and depends on the kind: a feedback meeting is a
    work order, and saying so up front is what turns a summary into something
    the agent acts on rather than merely reads.
    """
    documents = _meeting_documents(directory)
    if documents is None:
        return None
    target = os.path.realpath(directory)
    kind = _known_kind(target, documents)
    return (
        meeting_kinds.handoff_task(kind) + "\n\n"
        + context_store.summary_hint(context_store.load())
        + f"=== CUỘC HỌP: {os.path.basename(target)} ===\n\n"
        + documents
    )


@app.post("/meeting/handoff")
def meeting_handoff(req: MeetingFolderRequest):
    """The paste-into-Claude-Code text, and a copy of it on the clipboard."""
    text = _handoff_text(req.directory)
    if text is None:
        return {"ok": False, "error": "không đọc được cuộc họp này"}

    copied = False
    try:
        # Server and browser are the same machine here, so pbcopy reaches the
        # clipboard the user is actually about to paste from.
        result = subprocess.run(["pbcopy"], input=text, text=True, timeout=10)
        copied = result.returncode == 0
    except (OSError, subprocess.SubprocessError) as exc:
        logging.info("clipboard unavailable: %s", exc)

    return {"ok": True, "copied": copied, "text": text, "chars": len(text)}


# --- reading a summary aloud ------------------------------------------------

# Synthesis holds a 2.4 GB model while it runs, so exactly one job exists at a
# time. A request for a different meeting is refused rather than queued: the
# user is standing in front of the page waiting for it.
_tts_job: Dict[str, object] = {"directory": None, "state": "idle", "done": 0,
                               "total": 0, "error": None, "started": 0.0}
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
            if _tts_job["directory"] == directory:
                _tts_job.update(done=done, total=total)

    try:
        tts.synthesize(directory, text, voice, on_progress=progress)
    except Exception as exc:
        logging.info("tts failed for %s: %s", directory, exc)
        with _tts_lock:
            if _tts_job["directory"] == directory:
                _tts_job.update(state="error", error=str(exc))
        return
    with _tts_lock:
        if _tts_job["directory"] == directory:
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
        if _tts_job["state"] == "running":
            return {"ok": True, "state": "running"}
        _tts_job.update(directory=target, state="running", done=0, total=0,
                        error=None, started=time.time())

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
        started = _tts_job["started"] or 0.0
        # The bar can only move once per batch of eight, which is over a minute
        # apart. The clock is what shows it has not hung.
        elapsed = int(time.time() - started) if started else 0
        return {"state": _tts_job["state"], "done": _tts_job["done"],
                "total": _tts_job["total"], "error": _tts_job["error"],
                "elapsed": elapsed}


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


@app.post("/meeting/chat/stream")
def meeting_chat_stream(req: MeetingChatRequest):
    q = queue_mod.Queue()

    def _run():
        try:
            documents = _meeting_documents(req.directory)
            if documents is None:
                q.put({"type": "error", "message": "không đọc được cuộc họp này"})
                return

            provider = _get_active_provider(req.preferred_provider)
            if provider is None:
                q.put({"type": "error", "message": "Chưa có LLM nào khả dụng."})
                return

            # Only the Claude CLI can hold the meeting in a session of its own.
            # The others get the whole thing every time, as they always did.
            target = os.path.realpath(req.directory)
            sessions = provider.provider_name() == "claude-cli"
            # An empty history means a first question or a cleared conversation;
            # either way the session behind it is no longer the one to continue.
            resume = _chat_session(target, fresh=not req.history) if sessions else None

            streamed = []

            def emit(piece):
                streamed.append(piece)
                q.put({"type": "token", "text": piece})

            def ask_afresh():
                return provider.generate(
                    _chat_prompt(documents, req.history, req.question),
                    system_prompt=CHAT_SYSTEM,
                    on_token=emit,
                    **({"keep_session": True} if sessions else {}),
                )

            q.put({"type": "start"})
            try:
                if resume:
                    result = provider.generate(
                        req.question,
                        system_prompt=CHAT_SYSTEM,
                        on_token=emit,
                        session_id=resume,
                    )
                else:
                    result = ask_afresh()
            except SessionExpired:
                # The session died between questions. Resending the meeting is
                # the recovery, but only while nothing has reached the browser.
                if streamed:
                    raise
                logging.info("chat session for %s expired; starting a new one", target)
                resume, result = None, ask_afresh()

            if sessions and result.session_id:
                _remember_chat_session(target, result.session_id, continued=bool(resume))

            q.put({"type": "complete", "text": result.text, "provider": result.provider})
        except Exception as e:
            q.put({"type": "error", "message": str(e)})

    threading.Thread(target=_run, daemon=True).start()
    return StreamingResponse(_stream_from_queue(q), media_type="application/x-ndjson")
