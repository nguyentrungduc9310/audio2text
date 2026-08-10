import streamlit as st
import requests
import json
import time
import os

from core.meeting_pipeline import display_name
from core.tts import VOICES as TTS_VOICES

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Audio / Video → Text",
    page_icon="🎙",
    layout="wide"
)

st.title("🎙 Audio / Video → Text")


# ----------------------------
# Wait for server
# ----------------------------

with st.spinner("Connecting to server..."):

    while True:
        try:
            r = requests.get(f"{API_URL}/health", timeout=5)

            if r.status_code == 200:
                break

        except:
            pass

        time.sleep(1)


st.success("Server connected")


# ----------------------------
# Sidebar settings
# ----------------------------

st.sidebar.title("Settings")

FALLBACK_MODELS = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]

# Source languages for transcription. "auto" lets Whisper guess from the first
# 30 seconds, which misfires when a recording opens on silence or small talk.
SOURCE_LANGUAGES = {
    "ja": "Japanese (日本語)",
    "en": "English",
    "vi": "Vietnamese",
    "zh": "Chinese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "th": "Thai",
    "auto": "Auto-detect",
}

try:
    models_r = requests.get(f"{API_URL}/models", timeout=5)
    models_info = models_r.json() if models_r.status_code == 200 else {}
except Exception:
    models_info = {}

models = models_info.get("models") or FALLBACK_MODELS
default_model = models_info.get("default", "large-v3-turbo")
asr_backend = models_info.get("backend", "?")

model = st.sidebar.selectbox(
    "Whisper Model",
    models,
    index=models.index(default_model) if default_model in models else 0
)

BACKEND_LABELS = {
    "mlx": "MLX — Apple Silicon GPU",
    "ct2": "CTranslate2 — CPU",
}

st.sidebar.caption(f"Backend: {BACKEND_LABELS.get(asr_backend, asr_backend)}")

source_lang_choice = st.sidebar.selectbox(
    "Spoken Language",
    list(SOURCE_LANGUAGES.keys()),
    format_func=lambda x: SOURCE_LANGUAGES[x],
    index=0,
    help="Setting this explicitly is both faster and more accurate than auto-detect",
)

vad_filter = st.sidebar.checkbox(
    "VAD Filter",
    value=True,
    help="Voice Activity Detection — filters out non-speech segments"
)


# ----------------------------
# Sidebar: Post-Processing
# ----------------------------

st.sidebar.markdown("---")
st.sidebar.subheader("Post-Processing")

MEETING_CONTEXTS = {
    "general": "General",
    "technical": "Technical (Software/DevOps/AI)",
    "sales": "Sales / Business",
    "medical": "Medical / Healthcare",
    "legal": "Legal / Contracts",
}

# The domain a meeting is about (above) decides how terms are translated. This
# decides the shape of the summary, which is a different question: a feedback
# meeting has to come out as a work order, detailed enough for a coding agent to
# go and find the cause.
MEETING_KINDS = {
    "auto": "Tự nhận diện",
    "feedback": "Feedback / báo lỗi",
    "spec": "Spec / yêu cầu",
    "general": "Thường",
}

MEETING_KIND_TAGS = {
    "feedback": " · 🐞 feedback",
    "spec": " · 📐 spec",
}

MEETING_KIND_ICONS = {
    "feedback": "🐞",
    "spec": "📐",
    "general": "📄",
}

TARGET_LANGUAGES = {
    "vi": "Vietnamese",
    "en": "English",
    "zh": "Chinese (Simplified)",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "th": "Thai",
}

# Check LLM availability
llm_status = None
try:
    llm_r = requests.get(f"{API_URL}/llm/status", timeout=5)
    if llm_r.status_code == 200:
        llm_status = llm_r.json()
except:
    pass

llm_available = llm_status and llm_status.get("any_available", False)

if not llm_available:
    st.sidebar.warning("No LLM available. Install Ollama or configure an API key to enable summarize/translate.")


# ----------------------------
# Sidebar: LLM Provider (before feature toggles)
# ----------------------------

st.sidebar.subheader("LLM Provider")

claude_available = bool(llm_status and llm_status.get("claude", {}).get("available"))

# The Claude CLI runs on the subscription the user already pays for, so when it
# is present it is both the best and the cheapest option — offer it first.
PROVIDER_LABELS = {
    "claude": "Claude (gói đã mua)",
    "ollama": "Ollama (Local)",
    "api": "API (Cloud)",
}
provider_options = (["claude"] if claude_available else []) + ["ollama", "api"]

provider_choice = st.sidebar.selectbox(
    "Provider",
    provider_options,
    format_func=lambda x: PROVIDER_LABELS.get(x, x),
)

ollama_models = []

if provider_choice == "claude":
    claude_info = llm_status.get("claude", {})
    claude_model = st.sidebar.selectbox(
        "Model", claude_info.get("models", ["sonnet"]),
        index=0,
    )
    st.sidebar.caption("Không tốn phí API — dùng gói Claude đã đăng nhập.")
    try:
        requests.post(
            f"{API_URL}/llm/configure",
            json={"provider": "claude", "model": claude_model},
            timeout=5,
        )
    except Exception:
        pass

elif provider_choice == "ollama":
    if llm_status and llm_status.get("ollama", {}).get("available"):
        ollama_models = llm_status["ollama"].get("models", [])

    if not ollama_models:
        st.sidebar.text("No Ollama models found")
        st.sidebar.code("ollama pull qwen3.5:4b", language="bash")

elif provider_choice == "api":
    api_preset = st.sidebar.selectbox(
        "API Preset",
        ["openai", "claude", "gemini", "custom"],
        format_func=lambda x: {"openai": "OpenAI", "claude": "Claude", "gemini": "Gemini", "custom": "Custom"}.get(x, x),
    )

    api_key = st.sidebar.text_input("API Key", type="password")

    custom_base_url = ""
    custom_model = ""
    if api_preset == "custom":
        custom_base_url = st.sidebar.text_input("Base URL")
        custom_model = st.sidebar.text_input("Model Name")

    if api_key:
        configure_data = {
            "provider": "api",
            "api_key": api_key,
            "preset": api_preset if api_preset != "custom" else "",
            "base_url": custom_base_url,
            "model": custom_model,
        }
        try:
            requests.post(f"{API_URL}/llm/configure", json=configure_data, timeout=5)
        except:
            pass

st.sidebar.markdown("---")

# ----------------------------
# Sidebar: Feature toggles with inline model selectors
# ----------------------------

meeting_context = st.sidebar.selectbox(
    "Meeting Context",
    list(MEETING_CONTEXTS.keys()),
    format_func=lambda x: MEETING_CONTEXTS[x],
    disabled=not llm_available,
    help="Context helps the LLM translate domain terms correctly"
)

meeting_kind = st.sidebar.selectbox(
    "Loại cuộc họp (biên bản tự động)",
    list(MEETING_KINDS.keys()),
    format_func=lambda x: MEETING_KINDS[x],
    disabled=not llm_available,
    help="Quyết định bố cục bản tóm tắt. Feedback cho ra danh sách vấn đề đủ chi "
         "tiết để Claude Code đi tìm và sửa.",
)

tts_voice = st.sidebar.selectbox(
    "Giọng đọc biên bản",
    TTS_VOICES,
    help="Giọng dùng cho nút 🔊 Nghe ở tab Cuộc họp. Chỉ đọc được bản tóm tắt "
         "tiếng Việt.",
)

summarize_model = None
do_summarize = st.sidebar.checkbox(
    "Summarize transcript",
    value=False,
    disabled=not llm_available,
    help="Generate a structured summary in the original language"
)
if do_summarize and provider_choice == "ollama" and ollama_models:
    summarize_model = st.sidebar.selectbox(
        "Summarize Model", ollama_models, key="summarize_model_select")

translate_model = None
do_translate = st.sidebar.checkbox(
    "Translate",
    value=False,
    disabled=not llm_available,
    help="Translate transcript and summary to target language"
)
if do_translate and provider_choice == "ollama" and ollama_models:
    translate_model = st.sidebar.selectbox(
        "Translate Model", ollama_models, key="translate_model_select")

target_lang = st.sidebar.selectbox(
    "Target Language",
    list(TARGET_LANGUAGES.keys()),
    format_func=lambda x: TARGET_LANGUAGES[x],
    disabled=not llm_available,
)

# Glossary — saved on the server, so it survives a restart and automatic
# capture can use it without anyone opening this sidebar.
if "glossary_loaded" not in st.session_state:
    try:
        saved = requests.get(f"{API_URL}/glossary", timeout=5).json()
        st.session_state["glossary_input"] = saved.get("text", "")
    except Exception:
        st.session_state.setdefault("glossary_input", "")
    st.session_state["glossary_loaded"] = True

with st.sidebar.expander("Glossary (saved)"):
    glossary_text = st.text_area(
        "Term mappings (one per line: source=target)",
        height=120,
        help=(
            "e.g. 田中さん=Tanaka-san\ndeployment=triển khai\n\n"
            "Source terms are also fed to Whisper so it spells proper nouns "
            "correctly. Saved on this machine and applied to every meeting, "
            "including ones recorded automatically."
        ),
        key="glossary_input",
    )

    if st.button("Lưu glossary", use_container_width=True):
        try:
            result = requests.post(
                f"{API_URL}/glossary", json={"text": glossary_text}, timeout=5
            ).json()
            if result.get("status") == "saved":
                st.success(f"Đã lưu {result.get('count', 0)} thuật ngữ")
            else:
                st.error("Không ghi được file glossary")
        except Exception as e:
            st.error(str(e))

# Company context — what the projects are, what the shorthand means. Reaches
# Whisper (so names are heard right in the first place), the summariser and the
# translator.
if "context_loaded" not in st.session_state:
    try:
        st.session_state["context_input"] = requests.get(
            f"{API_URL}/context", timeout=5
        ).json().get("text", "")
    except Exception:
        st.session_state.setdefault("context_input", "")
    st.session_state["context_loaded"] = True

with st.sidebar.expander("Bối cảnh công ty (saved)"):
    context_text = st.text_area(
        "Dự án, thuật ngữ, cách gọi nội bộ",
        height=160,
        help=(
            "Mô tả công ty và các dự án đang chạy, tên sản phẩm, thuật ngữ hay "
            "dùng. Phần đầu được đưa vào cả prompt của Whisper nên tên riêng "
            "được nghe đúng ngay từ đầu; toàn bộ được dùng khi tóm tắt và dịch."
        ),
        key="context_input",
    )

    if st.button("Lưu bối cảnh", use_container_width=True):
        try:
            result = requests.post(
                f"{API_URL}/context", json={"text": context_text}, timeout=5
            ).json()
            if result.get("status") == "saved":
                st.success(f"Đã lưu {result.get('chars', 0)} ký tự")
            else:
                st.error("Không ghi được file bối cảnh")
        except Exception as e:
            st.error(str(e))

glossary = None
if glossary_text.strip():
    glossary = {}
    for line in glossary_text.strip().split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # A bare term still helps: it reaches Whisper as a hotword even when
        # nothing is being renamed.
        k, sep, v = line.partition("=")
        if k.strip():
            glossary[k.strip()] = (v.strip() or k.strip()) if sep else k.strip()


def transcribe_params():
    """Query params shared by the single-file and batch upload calls."""
    params = {"model": model, "vad_filter": vad_filter}

    if source_lang_choice != "auto":
        params["language"] = source_lang_choice

    if glossary:
        params["glossary"] = json.dumps(glossary, ensure_ascii=False)

    return params


# ----------------------------
# Helper: post-processing
# ----------------------------

def _stream_ndjson(url, request_data):
    """Make a streaming NDJSON request, yield parsed events."""
    try:
        r = requests.post(url, json=request_data, stream=True, timeout=600)
    except requests.exceptions.Timeout:
        yield {"type": "error", "message": "Request timed out. Try a shorter text or faster model."}
        return
    except Exception as e:
        yield {"type": "error", "message": str(e)}
        return

    if r.status_code != 200:
        yield {"type": "error", "message": "Request failed"}
        return

    for line in r.iter_lines(decode_unicode=True):
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def _render_stream(events_iter, status_widget):
    """Consume NDJSON events, render streaming tokens in status widget. Returns result dict or None."""
    current_text = ""
    text_placeholder = None
    data = None

    for event in events_iter:
        if event["type"] == "step_start":
            current_text = ""
            model_name = event.get("model", "?")
            status_widget.write(f"**{event['label']}** (model: `{model_name}`)")
            text_placeholder = status_widget.empty()
        elif event["type"] == "token":
            current_text += event["content"]
            if text_placeholder:
                text_placeholder.markdown(current_text + " ▌")
        elif event["type"] == "step_done":
            if text_placeholder and current_text:
                text_placeholder.markdown(current_text)
            text_placeholder = None
        elif event["type"] == "complete":
            data = event["result"]
        elif event["type"] == "error":
            status_widget.error(event["message"])
            return None

    return data


def run_summarize_step(text, source_lang, key_prefix):
    """Call /summarize/stream and store result in session_state."""
    request_data = {
        "text": text,
        "source_lang": source_lang,
        "llm_model": summarize_model,
        "preferred_provider": provider_choice,
    }

    with st.status("Summarizing...", expanded=True) as status:
        events = _stream_ndjson(f"{API_URL}/summarize/stream", request_data)
        data = _render_stream(events, status)

        if data is None:
            status.update(label="Summarization failed", state="error")
            return
        if "error" in data:
            st.error(f"Summarization error: {data['error']}")
            status.update(label="Summarization failed", state="error")
            return

        status.update(label="Summarization complete!", state="complete", expanded=False)

    st.session_state[f"pp_summary_{key_prefix}"] = data


def run_translate_step(text, segments, source_lang, summary_text, key_prefix):
    """Call /translate/stream and store result in session_state."""
    request_data = {
        "text": text,
        "summary": summary_text,
        "segments": segments,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "meeting_context": meeting_context,
        "glossary": glossary,
        "llm_model": translate_model,
        "preferred_provider": provider_choice,
    }

    with st.status("Translating...", expanded=True) as status:
        events = _stream_ndjson(f"{API_URL}/translate/stream", request_data)
        data = _render_stream(events, status)

        if data is None:
            status.update(label="Translation failed", state="error")
            return
        if "error" in data:
            st.error(f"Translation error: {data['error']}")
            status.update(label="Translation failed", state="error")
            return

        status.update(label="Translation complete!", state="complete", expanded=False)

    st.session_state[f"pp_translate_{key_prefix}"] = data


def show_post_processing(text, segments, language, key_prefix="single"):
    """Show step-by-step post-processing with separate Summarize and Translate buttons."""

    if not do_summarize and not do_translate:
        st.info("Enable Summarize or Translate in the sidebar to use post-processing.")
        return

    source_lang = language if language != "unknown" else "en"

    # --- Step 1: Summarize ---
    if do_summarize:
        st.subheader("Step 1: Summarize")
        if st.button("Summarize", key=f"btn_summarize_{key_prefix}"):
            run_summarize_step(text, source_lang, key_prefix)

        summary_key = f"pp_summary_{key_prefix}"
        if summary_key in st.session_state:
            summary_data = st.session_state[summary_key]
            st.markdown(summary_data["summary"])
            st.download_button(
                "Download Summary",
                summary_data["summary"],
                file_name="summary.txt",
                key=f"dl_summary_{key_prefix}",
            )

    # --- Step 2: Translate ---
    if do_translate:
        step_label = "Step 2: Translate" if do_summarize else "Translate"
        st.subheader(step_label)
        if st.button("Translate", key=f"btn_translate_{key_prefix}"):
            summary_text = st.session_state.get(f"pp_summary_{key_prefix}", {}).get("summary")
            run_translate_step(text, segments, source_lang, summary_text, key_prefix)

        translate_key = f"pp_translate_{key_prefix}"
        if translate_key in st.session_state:
            tr_data = st.session_state[translate_key]

            # Translated summary
            if tr_data.get("translated_summary"):
                st.markdown(f"**Translated Summary ({TARGET_LANGUAGES.get(target_lang, target_lang)})**")
                st.markdown(tr_data["translated_summary"])
                st.download_button(
                    "Download Translated Summary",
                    tr_data["translated_summary"],
                    file_name="translated_summary.txt",
                    key=f"dl_tr_summary_{key_prefix}",
                )

            # Translated full text
            if tr_data.get("translated_text"):
                st.markdown(f"**Translated Full Text ({TARGET_LANGUAGES.get(target_lang, target_lang)})**")
                st.text_area(
                    "Translated text",
                    tr_data["translated_text"],
                    height=300,
                    key=f"translated_text_{key_prefix}",
                )
                st.download_button(
                    "Download Translated Text",
                    tr_data["translated_text"],
                    file_name="translated_text.txt",
                    key=f"dl_tr_text_{key_prefix}",
                )

            # Translated timeline
            if tr_data.get("translated_segments"):
                st.markdown(f"**Translated Timeline ({TARGET_LANGUAGES.get(target_lang, target_lang)})**")
                timeline_box = st.container(height=400)
                with timeline_box:
                    for seg in tr_data["translated_segments"]:
                        start_s = round(seg["start"], 2)
                        end_s = round(seg["end"], 2)
                        st.write(f"[{start_s}s - {end_s}s] {seg['text']}")

            if tr_data.get("translated_srt"):
                st.download_button(
                    "Download Translated SRT",
                    tr_data["translated_srt"],
                    file_name="translated_subtitle.srt",
                    key=f"dl_tr_srt_{key_prefix}",
                )


# ----------------------------
# Mode selection
# ----------------------------

tab_meeting, tab_ask, tab_single, tab_batch, tab_summarize, tab_translate = st.tabs([
    "🔴 Cuộc họp",
    "💬 Hỏi đáp",
    "🎤 Transcribe",
    "📁 Batch",
    "📝 Summarize",
    "🌐 Translate",
])

SUPPORTED_TYPES = [
    "mp3",
    "wav",
    "m4a",
    "mp4",
    "mov",
    "mkv",
    "avi"
]


# ----------------------------
# Meeting Mode
# ----------------------------

def _meeting_get(path, **params):
    try:
        r = requests.get(f"{API_URL}{path}", params=params, timeout=15)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


def _meeting_post(path, payload=None, **params):
    try:
        r = requests.post(f"{API_URL}{path}", json=payload, params=params, timeout=30)
        return r.json() if r.status_code == 200 else {}
    except Exception as e:
        return {"error": str(e)}

def _meeting_bytes(path, **params):
    """Fetch a binary artefact — st.audio needs the bytes, not a URL."""
    try:
        r = requests.get(f"{API_URL}{path}", params=params, timeout=60)
        return r.content if r.status_code == 200 else None
    except Exception:
        return None


@st.cache_data(show_spinner=False, max_entries=4)
def _tts_audio(directory):
    """The spoken summary, held so a rerun does not refetch three megabytes.

    Keyed on the folder alone. The file only changes when synthesis runs again,
    and that path clears this cache itself.
    """
    return _meeting_bytes("/meeting/tts/audio", directory=directory)


def _clear_tts_state():
    for key in ("tts_dir", "tts_name", "tts_started", "tts_error"):
        st.session_state.pop(key, None)


# One fragment draws the whole strip: the bar while synthesis runs, the player
# when it is done. It must never call st.rerun(scope="app").
#
# That was the first design and it froze the page. meeting_panel (3s) and
# meeting_list_panel (5s) are also auto-rerunning, and Streamlit coalesces a
# pending full-app rerun into a fragment-only one the moment either of them
# ticks — ScriptRequests.request_rerun appends the incoming fragment id to the
# queue, and an empty queue is exactly what "rerun the whole app" looks like.
# The full run never happened, the player was never drawn, and this fragment
# stopped with the bar frozen at "0/?".
#
# Polling here also means the strip notices a new tts_dir on its own, so nothing
# else has to reach the main script either.
@st.fragment(run_every=2)
def _render_tts_player():
    directory = st.session_state.get("tts_dir")
    if not directory:
        return

    name = display_name(st.session_state.get("tts_name", ""))

    if not st.session_state.get("tts_started"):
        st.session_state["tts_started"] = True
        result = _meeting_post("/meeting/tts", {
            "directory": directory, "voice": tts_voice,
        })
        if not result.get("ok"):
            st.session_state["tts_error"] = result.get(
                "error", "không tạo được giọng đọc")

    if not st.session_state.get("tts_error"):
        status = _meeting_get("/meeting/tts/status", directory=directory)
        state = status.get("state")
        if state == "error":
            st.session_state["tts_error"] = status.get(
                "error", "không tạo được giọng đọc")
        elif state == "ready":
            st.caption(f"🔊 {name}")
            # Identical bytes every tick, so Streamlit hands the browser the
            # same media URL and the element playing the audio is left alone.
            audio = _tts_audio(directory)
            if audio:
                st.audio(audio, format="audio/mp4")
            else:
                st.caption("Không tải được file âm thanh.")
        elif state == "running":
            done, total = int(status.get("done") or 0), int(status.get("total") or 0)
            elapsed = int(status.get("elapsed") or 0)
            st.progress(
                done / total if total else 0.0,
                text=f"Đang tạo giọng đọc… {done}/{total or '?'} đoạn "
                     f"· {elapsed // 60:d}:{elapsed % 60:02d}",
            )
        else:
            # The server forgot the job — it restarted, or another meeting took
            # the single slot. Asking again is idempotent: it answers "ready"
            # from the cache or starts over.
            st.session_state["tts_started"] = False
            st.caption("🔊 Đang chuẩn bị…")

    if st.session_state.get("tts_error"):
        st.warning(f"🔊 {name}: {st.session_state['tts_error']}")

    # A button inside a fragment reruns only the fragment, which is all this
    # needs: with tts_dir gone the next pass draws nothing.
    if st.button("Đóng", key="tts_close", use_container_width=False):
        _clear_tts_state()


def _render_meeting_list():
    meetings = _meeting_get("/meeting/list", limit=15).get("meetings", [])
    if not meetings:
        st.caption("Chưa có cuộc họp nào được ghi.")

    for meeting in meetings:
        badge = "✅" if meeting["has_summary"] else "📄"
        kind_tag = MEETING_KIND_TAGS.get(meeting.get("kind"), "")
        with st.expander(f"{badge} {meeting['name']}{kind_tag}"):
            if not meeting["has_transcript"]:
                st.caption("Đang xử lý…")
                continue

            views = ["summary", "transcript"]
            if meeting.get("has_original"):
                views.insert(1, "original")
            what = st.radio(
                "Xem", views,
                format_func=lambda x: {
                    "summary": "Tóm tắt", "original": "Tóm tắt (gốc)",
                }.get(x, "Biên bản"),
                horizontal=True, key=f"what_{meeting['name']}",
                label_visibility="collapsed",
            )
            content = _meeting_get(
                "/meeting/read", directory=meeting["directory"], what=what
            )
            if content.get("error"):
                st.caption(content["error"])
            else:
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
                    # Only the Vietnamese summary. transcript.txt and
                    # summary.original.md are in whatever language was spoken,
                    # and this voice reads Vietnamese.
                    if what == "summary" and st.button(
                            "🔊 Nghe", key=f"tts_{meeting['name']}",
                            use_container_width=True):
                        st.session_state["tts_dir"] = meeting["directory"]
                        st.session_state["tts_name"] = meeting["name"]
                        st.session_state["tts_started"] = False
                        st.session_state.pop("tts_error", None)
                        # A different voice or an edited summary means new
                        # audio for the same folder.
                        _tts_audio.clear()
                        st.rerun(scope="app")
            col_open, col_copy = st.columns(2)
            with col_open:
                if st.button("📂 Mở thư mục gốc", key=f"open_{meeting['name']}",
                             use_container_width=True):
                    result = _meeting_post("/meeting/open",
                                           {"directory": meeting["directory"]})
                    if not result.get("ok"):
                        st.error(result.get("error", "không mở được"))
            with col_copy:
                if st.button("📋 Chép cho Claude Code", key=f"cc_{meeting['name']}",
                             use_container_width=True):
                    st.session_state[f"handoff_{meeting['name']}"] = _meeting_post(
                        "/meeting/handoff", {"directory": meeting["directory"]}
                    )

            handoff = st.session_state.get(f"handoff_{meeting['name']}")
            if handoff:
                if not handoff.get("ok"):
                    st.error(handoff.get("error", "không chuẩn bị được nội dung"))
                elif handoff.get("copied"):
                    st.success(
                        f"Đã chép {handoff['chars']:,} ký tự — dán thẳng vào Claude Code."
                    )
                else:
                    # No clipboard here (a container, say). The text is still the
                    # point, so show it rather than reporting failure.
                    st.warning("Không dùng được clipboard — chép tay từ ô dưới.")
                if handoff.get("text"):
                    with st.expander("Xem nội dung sẽ dán"):
                        st.code(handoff["text"], language="markdown")

            st.code(f"cd {meeting['directory']} && claude", language="bash")
            st.caption("Hoặc chạy lệnh trên để hỏi Claude ngay trong thư mục đó.")


with tab_meeting:
    status = _meeting_get("/meeting/status")

    if not status.get("available"):
        st.warning(
            "Chưa ghi âm được cuộc họp: "
            + (status.get("unavailable_reason") or "không kết nối được server")
        )
        st.caption("Chạy `./setup.sh` để biên dịch bộ ghi âm.")
    else:
        # Auto-capture starts without anyone touching the UI, so push the current
        # sidebar settings to the server instead of letting it run on defaults.
        _meeting_post("/meeting/options", {
            "model": model,
            "language": None if source_lang_choice == "auto" else source_lang_choice,
            "glossary": glossary or None,
            "preferred_provider": provider_choice,
            "target_lang": target_lang,
            "meeting_context": meeting_context,
            "meeting_kind": meeting_kind,
        })

        @st.fragment(run_every=3)
        def meeting_panel():
            state = _meeting_get("/meeting/status")
            recording = state.get("recording")

            left, right = st.columns([2, 1])

            with left:
                if recording:
                    elapsed = int(state.get("elapsed") or 0)
                    st.markdown(
                        f"### 🔴 Đang ghi — {elapsed // 60:02d}:{elapsed % 60:02d}"
                    )
                    st.caption(state.get("status") or "")
                    if st.button("⏹ Dừng và tạo biên bản", type="primary",
                                 use_container_width=True):
                        _meeting_post("/meeting/stop")
                        st.rerun()
                elif state.get("status") not in (None, "idle"):
                    st.markdown("### ⚙️ Đang xử lý")
                    st.caption(state.get("status"))
                    st.progress(0.5)
                else:
                    in_call = state.get("in_call")
                    st.markdown("### ⚪️ Chưa ghi")
                    st.caption(
                        "Đang có cuộc gọi Teams — sẽ tự ghi sau ít giây."
                        if in_call else
                        "Sẽ tự bật khi bạn vào họp Teams."
                    )
                    if st.button("⏺ Ghi ngay", use_container_width=True):
                        result = _meeting_post("/meeting/start", {
                            "model": model,
                            "language": None if source_lang_choice == "auto"
                            else source_lang_choice,
                            "glossary": glossary or None,
                            "preferred_provider": provider_choice,
                            "target_lang": target_lang,
                            "meeting_context": meeting_context,
                        })
                        if result.get("error"):
                            st.error(result["error"])
                        st.rerun()

            with right:
                auto = st.toggle("Tự động ghi", value=bool(state.get("auto")))
                if auto != bool(state.get("auto")):
                    _meeting_post("/meeting/auto", None, enabled=auto)
                st.caption("Nhận diện qua micro của Teams.")

            last = state.get("last") or {}
            if last.get("error"):
                st.error(f"Lần gần nhất lỗi: {last['error']}")
            elif last.get("summary_error"):
                st.warning(
                    f"Đã có biên bản nhưng chưa tóm tắt được: {last['summary_error']}"
                )

        meeting_panel()

        st.markdown("---")
        st.subheader("Các cuộc họp gần đây")

        # Called unconditionally, even with nothing to play: this is where the
        # fragment gets registered, and an unregistered fragment has no timer.
        _render_tts_player()

        # This list has to refresh too. Rendered once at page load it showed the
        # folder as it looked mid-processing — empty, still named by timestamp —
        # and never updated, so a finished meeting read "Chưa có biên bản" while
        # its transcript and summary sat on disk.
        @st.fragment(run_every=5)
        def meeting_list_panel():
            _render_meeting_list()

        meeting_list_panel()




# ----------------------------
# Ask about a meeting
# ----------------------------

def _askable_meetings():
    return [
        m for m in _meeting_get("/meeting/list", limit=30).get("meetings", [])
        if m["has_transcript"]
    ]


# The picker refreshes on its own. A dropdown filled once at page load never
# grew, so the meeting that had just finished could not be chosen at all — and
# the name it showed was the raw folder name, which is built to be typed at a
# shell rather than read in a list.
@st.fragment(run_every=10)
def _render_meeting_picker():
    meetings = _askable_meetings()
    st.caption(f"{len(meetings)} cuộc họp")

    with st.container(height=430):
        for meeting in meetings:
            chosen = meeting["directory"] == st.session_state.get("ask_dir")
            label = MEETING_KIND_ICONS.get(meeting.get("kind"), "📄") + " " + \
                display_name(meeting["name"])
            if st.button(label, key=f"pick_{meeting['name']}",
                         use_container_width=True,
                         type="primary" if chosen else "secondary"):
                st.session_state["ask_dir"] = meeting["directory"]
                # The chat lives outside this fragment, so the whole page has to
                # redraw for the answer pane to follow the selection.
                st.rerun(scope="app")


def _render_chat(chosen, directory, history_key):
    col_a, col_b = st.columns([4, 1])
    with col_a:
        st.caption(f"Đang hỏi về: {chosen['name']}")
    with col_b:
        if st.button("Xoá hội thoại", use_container_width=True):
            st.session_state[history_key] = []
            st.rerun()

    for turn in st.session_state[history_key]:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])

    question = st.chat_input("Hỏi bất cứ điều gì về cuộc họp này…")
    if question:
        st.session_state[history_key].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            answer = ""
            try:
                events = _stream_ndjson(f"{API_URL}/meeting/chat/stream", {
                    "directory": directory,
                    "question": question,
                    # Enough to follow up on, without resending the whole
                    # conversation alongside the whole transcript.
                    "history": st.session_state[history_key][-7:-1],
                    "preferred_provider": provider_choice,
                })
                for event in events:
                    if event.get("type") == "token":
                        answer += event.get("text", "")
                        placeholder.markdown(answer + "▌")
                    elif event.get("type") == "complete":
                        answer = event.get("text") or answer
                    elif event.get("type") == "error":
                        st.error(event.get("message", "lỗi không rõ"))
            except Exception as e:
                st.error(str(e))

            placeholder.markdown(answer or "_(không có trả lời)_")

        if answer:
            st.session_state[history_key].append(
                {"role": "assistant", "content": answer}
            )


with tab_ask:
    st.subheader("Hỏi sâu về một cuộc họp")

    _askable = _askable_meetings()

    if not _askable:
        st.caption("Chưa có cuộc họp nào có biên bản để hỏi.")
    else:
        # Default to the newest, and recover if the chosen folder was renamed
        # by the pipeline or deleted between reruns.
        _known = {m["directory"]: m for m in _askable}
        if st.session_state.get("ask_dir") not in _known:
            st.session_state["ask_dir"] = _askable[0]["directory"]

        _chosen = _known[st.session_state["ask_dir"]]
        _history_key = f"chat_{_chosen['directory']}"
        st.session_state.setdefault(_history_key, [])

        col_chat, col_list = st.columns([3, 1], gap="medium")

        with col_list:
            _render_meeting_picker()

        with col_chat:
            _render_chat(_chosen, _chosen["directory"], _history_key)


# ----------------------------
# Single File Mode
# ----------------------------

with tab_single:

    file = st.file_uploader(
        "Upload audio or video",
        type=SUPPORTED_TYPES
    )

    if file:

        st.write("File:", file.name)

        if st.button("Start Transcription"):

            # Clear old post-processing results and edited transcript
            for key in list(st.session_state.keys()):
                if key.startswith("pp_summary_single") or key.startswith("pp_translate_single"):
                    del st.session_state[key]
            if "edit_transcript" in st.session_state:
                del st.session_state["edit_transcript"]

            # Upload via batch endpoint (single file)
            upload_r = requests.post(
                f"{API_URL}/batch/upload",
                params=transcribe_params(),
                files=[("files", (file.name, file))],
                timeout=60
            )

            if upload_r.status_code != 200:

                st.error("Upload failed — server returned an error")

            else:

                job_id = upload_r.json()["job_ids"][0]

                progress = st.progress(0)
                status_text = st.empty()
                live_segments = st.container()
                start_time = time.time()
                displayed_count = 0

                while True:

                    elapsed = time.time() - start_time
                    mins, secs = divmod(int(elapsed), 60)

                    status_r = requests.get(
                        f"{API_URL}/batch/status/{job_id}",
                        timeout=10
                    )

                    if status_r.status_code != 200:
                        status_text.text(f"Checking status... ({mins}m {secs}s)")
                        time.sleep(2)
                        continue

                    job = status_r.json()
                    status = job["status"]
                    pct = job["progress"]
                    stage = job.get("stage") or status

                    progress.progress(pct)
                    status_text.text(f"{stage} — {pct}% ({mins}m {secs}s)")

                    # Display new segments as they arrive
                    new_segments = job.get("segments", [])
                    if len(new_segments) > displayed_count:
                        with live_segments:
                            for seg in new_segments[displayed_count:]:
                                start_s = round(seg["start"], 2)
                                end_s = round(seg["end"], 2)
                                st.write(f"[{start_s}s - {end_s}s] {seg['text']}")
                        displayed_count = len(new_segments)

                    if status == "completed":
                        break

                    if status == "failed":
                        progress.empty()
                        status_text.empty()
                        error_msg = job.get("error") or "Unknown error"
                        st.error(f"Transcription failed: {error_msg}")
                        st.stop()

                    time.sleep(2)

                status_text.empty()
                live_segments.empty()

                # Fetch result
                result_r = requests.get(
                    f"{API_URL}/batch/result/{job_id}",
                    timeout=10
                )

                if result_r.status_code != 200:

                    st.error("Failed to fetch transcription result")

                else:

                    data = result_r.json().get("result", {})

                    # Store in session state for persistent display
                    st.session_state["last_text"] = data.get("text", "")
                    st.session_state["last_segments"] = data.get("segments", [])
                    st.session_state["last_srt"] = data.get("srt", "")
                    st.session_state["last_language"] = data.get("language", "unknown")

                    st.rerun()

    # Display results from session_state (persists across reruns)
    if "last_text" in st.session_state:
        text = st.session_state["last_text"]
        segments = st.session_state["last_segments"]
        srt = st.session_state["last_srt"]
        language = st.session_state["last_language"]

        st.success("Transcription complete")
        st.info(f"Detected language: **{language}**")

        st.subheader("Full Text")
        edited_text = st.text_area("Transcript", text, height=300, key="edit_transcript")

        st.subheader("Timeline")
        timeline_box = st.container(height=400)
        with timeline_box:
            for seg in segments:
                start_s = round(seg["start"], 2)
                end_s = round(seg["end"], 2)
                st.write(f"[{start_s}s - {end_s}s] {seg['text']}")

        st.subheader("Download")
        col1, col2 = st.columns(2)
        with col1:
            st.download_button("Download TXT", edited_text, file_name="transcript.txt")
        with col2:
            st.download_button("Download SRT", srt, file_name="subtitle.srt")

        if llm_available and (do_summarize or do_translate):
            st.markdown("---")
            st.subheader("Post-Processing")
            show_post_processing(edited_text, segments, language, key_prefix="single")


# ----------------------------
# Batch Processing Mode
# ----------------------------

with tab_batch:

    files = st.file_uploader(
        "Upload multiple audio or video files",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True
    )

    if files:

        st.write(f"Selected {len(files)} file(s)")

        for f in files:
            st.write(f"  - {f.name}")

        if st.button("Start Batch Transcription"):

            with st.spinner("Uploading files..."):

                upload_files = [
                    ("files", (f.name, f))
                    for f in files
                ]

                r = requests.post(
                    f"{API_URL}/batch/upload",
                    params=transcribe_params(),
                    files=upload_files,
                    timeout=60
                )

            if r.status_code != 200:

                st.error("Batch upload failed")

            else:

                job_ids = r.json()["job_ids"]

                st.session_state["batch_jobs"] = job_ids

                st.success(f"Submitted {len(job_ids)} job(s)")

    # ----------------------------
    # Batch status + results
    # ----------------------------

    if "batch_jobs" in st.session_state:

        st.subheader("Queue Status")

        job_ids = st.session_state["batch_jobs"]

        all_done = True

        for job_id in job_ids:

            status_r = requests.get(f"{API_URL}/batch/status/{job_id}", timeout=10)

            if status_r.status_code != 200:
                continue

            job = status_r.json()

            status = job["status"]
            progress = job["progress"]
            filename = job["filename"]

            if status not in ["completed", "failed"]:
                all_done = False

            icon = "⏳"

            if status == "completed":
                icon = "✅"
            elif status == "failed":
                icon = "❌"
            elif status == "processing":
                icon = "🔄"

            st.write(f"{icon} **{filename}** — {status} ({progress}%)")

            if status == "completed":

                result_r = requests.get(f"{API_URL}/batch/result/{job_id}", timeout=10)

                if result_r.status_code == 200:

                    result = result_r.json().get("result", {})

                    text = result.get("text", "")
                    srt = result.get("srt", "")
                    language = result.get("language", "unknown")
                    segments = result.get("segments", [])

                    with st.expander(f"Results — {filename}"):

                        st.info(f"Detected language: **{language}**")

                        st.text_area(
                            "Transcript",
                            text,
                            height=200,
                            key=f"txt_{job_id}"
                        )

                        col1, col2 = st.columns(2)

                        base_name = filename.rsplit(".", 1)[0]

                        with col1:

                            st.download_button(
                                "Download TXT",
                                text,
                                file_name=f"{base_name}.txt",
                                key=f"dl_txt_{job_id}"
                            )

                        with col2:

                            st.download_button(
                                "Download SRT",
                                srt,
                                file_name=f"{base_name}.srt",
                                key=f"dl_srt_{job_id}"
                            )

                        # Batch post-processing per file
                        if llm_available and (do_summarize or do_translate):
                            st.markdown("---")
                            show_post_processing(text, segments, language, key_prefix=f"batch_{job_id}")

            elif status == "failed":

                st.error(f"Error: {job.get('error') or 'Unknown error'}")

        if not all_done:

            time.sleep(2)

            st.rerun()


# ----------------------------
# Standalone Summarize Tab
# ----------------------------

with tab_summarize:

    if not llm_available:
        st.warning("No LLM available. Install Ollama or configure an API key in the sidebar.")
    else:
        sum_input = st.text_area(
            "Text to summarize",
            height=300,
            key="standalone_sum_input",
            placeholder="Paste or type the text you want to summarize...",
        )

        if st.button("Summarize", key="btn_standalone_summarize", disabled=not sum_input.strip()):
            for key in list(st.session_state.keys()):
                if key.startswith("pp_summary_standalone_sum"):
                    del st.session_state[key]
            run_summarize_step(sum_input.strip(), "auto", "standalone_sum")

        summary_key = "pp_summary_standalone_sum"
        if summary_key in st.session_state:
            summary_data = st.session_state[summary_key]
            st.subheader("Summary")
            st.markdown(summary_data["summary"])
            st.download_button(
                "Download Summary",
                summary_data["summary"],
                file_name="summary.txt",
                key="dl_standalone_summary",
            )


# ----------------------------
# Standalone Translate Tab
# ----------------------------

with tab_translate:

    if not llm_available:
        st.warning("No LLM available. Install Ollama or configure an API key in the sidebar.")
    else:
        tr_source_lang = st.selectbox(
            "Source Language",
            list(TARGET_LANGUAGES.keys()),
            format_func=lambda x: TARGET_LANGUAGES[x],
            index=1,
            key="standalone_tr_source_lang",
        )

        tr_input = st.text_area(
            "Text to translate",
            height=300,
            key="standalone_tr_input",
            placeholder="Paste or type the text you want to translate...",
        )

        st.info(f"Target language: **{TARGET_LANGUAGES.get(target_lang, target_lang)}** (set in sidebar)")

        if st.button("Translate", key="btn_standalone_translate", disabled=not tr_input.strip()):
            for key in list(st.session_state.keys()):
                if key.startswith("pp_translate_standalone_tr"):
                    del st.session_state[key]
            run_translate_step(
                tr_input.strip(),
                segments=None,
                source_lang=tr_source_lang,
                summary_text=None,
                key_prefix="standalone_tr",
            )

        translate_key = "pp_translate_standalone_tr"
        if translate_key in st.session_state:
            tr_data = st.session_state[translate_key]

            if tr_data.get("translated_text"):
                st.subheader(f"Translation ({TARGET_LANGUAGES.get(target_lang, target_lang)})")
                st.text_area(
                    "Translated text",
                    tr_data["translated_text"],
                    height=300,
                    key="standalone_translated_text",
                )
                st.download_button(
                    "Download Translation",
                    tr_data["translated_text"],
                    file_name="translation.txt",
                    key="dl_standalone_translation",
                )
