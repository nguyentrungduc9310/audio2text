"""Everything that happens after the recording stops.

Two tracks in, a folder you can open and read out. The transcript is the artefact
worth protecting: if summarisation fails the transcript still lands on disk, and
a failed summary is reported rather than written as an empty file.
"""

import json
import logging
import os
import re
import subprocess
import unicodedata
from typing import Callable, Dict, List, Optional

from core.meeting_recorder import (
    ME_LABEL,
    THEM_LABEL,
    alignment_offset,
    audio_duration,
    content_overlap,
    drop_degenerate_segments,
    drop_echo_segments,
    format_labelled_transcript,
    merge_speaker_segments,
    shift_segments,
    tracks_are_duplicates,
)
from core import context_store
from core import meeting_kind as kinds
from core.subtitle import generate_srt
from core.summarizer import Summarizer
from core.translator import Translator

logger = logging.getLogger(__name__)

SUMMARY_INSTRUCTION = (
    "Đây là biên bản một cuộc họp, đã tách theo người nói: "
    f"[{ME_LABEL}] là người ghi âm, [{THEM_LABEL}] là những người còn lại.\n\n"
)

# Without headphones both tracks hear the same room, so there is nothing to
# label with. Saying so is better than inventing labels — and the participants
# name each other constantly, which is a better source of attribution anyway.
SUMMARY_INSTRUCTION_UNLABELLED = (
    "Đây là biên bản một cuộc họp. Bản ghi không tách được người nói, "
    "nên hãy suy ra ai nói gì từ chính nội dung — trong họp mọi người "
    "thường gọi tên nhau. Chỉ gán tên khi ngữ cảnh đủ rõ; nếu không chắc "
    "thì viết chung, đừng đoán bừa.\n\n"
)


def roster_hint(glossary: Optional[Dict[str, str]]) -> str:
    """Tell the summariser who is in the room, from the saved glossary.

    Whisper mangles names it has never seen, so the same person turns up spelled
    three ways in one transcript. Listing the real ones lets the summary put
    them back together.
    """
    if not glossary:
        return ""
    names = []
    for source, target in glossary.items():
        names.append(f"{source} ({target})" if target and target != source else source)
    return (
        "Những tên/thuật ngữ sau là của công ty này, bản ghi có thể viết sai "
        "chính tả chúng — hãy dùng đúng dạng này: "
        + ", ".join(names) + ".\n\n"
    )

FOLLOWUP_NOTE = """# Cuộc họp {name}

Thư mục này chứa bản ghi và biên bản của một cuộc họp.

- `transcript.txt` — biên bản đầy đủ, có nhãn người nói, theo ngôn ngữ đã nói
- `transcript.srt` — phụ đề theo mốc thời gian
- `summary.md` — bản tóm tắt, đã dịch sang ngôn ngữ bạn đọc
- `summary.original.md` — tóm tắt theo ngôn ngữ gốc (chỉ có khi đã dịch)
- `meeting.m4a` — file âm thanh đã trộn

Hai file WAV thô đã bị xoá sau khi nhận dạng xong; đặt `A2T_KEEP_RAW_TRACKS=1`
nếu bạn muốn giữ lại.

Nhãn `[{me}]` là người ghi âm, `[{them}]` là những người còn lại.

Hỏi thẳng về nội dung cuộc họp — biên bản đã nằm sẵn trong thư mục này.
"""


TITLE_INSTRUCTION = (
    "Đặt một tiêu đề ngắn cho cuộc họp sau, tối đa 8 từ, bằng tiếng Việt. "
    "Chỉ trả về đúng tiêu đề, không giải thích, không dấu ngoặc kép.\n\n"
)

TITLE_SYSTEM = "Bạn đặt tiêu đề ngắn gọn cho biên bản họp. Chỉ trả về tiêu đề."

# Enough transcript to know what a meeting was about, without paying to send all
# of a two-hour one just to name the folder.
TITLE_SAMPLE_CHARS = 3000

MAX_SLUG_LENGTH = 60


def slugify(title: str) -> str:
    """Turn a title into something safe and readable as a folder name.

    Diacritics are stripped rather than kept: the folder name gets typed into a
    terminal to continue the conversation with Claude, and `cd` against Vietnamese
    tone marks is needless friction.
    """
    text = unicodedata.normalize("NFKD", title or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("đ", "d").replace("Đ", "D")
    text = re.sub(r"[^\w\s-]", "", text, flags=re.ASCII)
    text = re.sub(r"[\s_]+", "-", text.strip()).strip("-").lower()
    text = re.sub(r"-{2,}", "-", text)
    return text[:MAX_SLUG_LENGTH].strip("-")


FOLDER_NAME = re.compile(r"^(\d{4})-(\d{2})-(\d{2})-(\d{2})(\d{2})(?:-(.*))?$")


def display_name(folder: str, width: int = 42) -> str:
    """A folder name as something to read in a list.

    `2026-08-03-0909-chinh-sua-giao-dien-man-hinh` is fine to type at a shell
    and unreadable in a picker, so the timestamp becomes a time and the slug
    becomes words again. Anything that does not look like a meeting folder is
    returned untouched — better an odd label than a crash.
    """
    match = FOLDER_NAME.match(folder or "")
    if not match:
        return folder or ""

    _, month, day, hour, minute, slug = match.groups()
    when = f"{day}/{month} {hour}:{minute}"
    if not slug:
        return when

    words = slug.replace("-", " ").strip()
    if len(words) > width:
        words = words[:width].rsplit(" ", 1)[0] + "…"
    return f"{when} · {words}"


def rename_meeting(directory: str, slug: str) -> str:
    """Append a slug to the folder name. Returns the path actually in use."""
    if not slug:
        return directory

    parent = os.path.dirname(directory)
    target = os.path.join(parent, f"{os.path.basename(directory)}-{slug}")
    if os.path.exists(target):
        return directory
    try:
        os.rename(directory, target)
        return target
    except OSError as exc:
        # A name is a convenience; never lose a meeting over one.
        logger.warning("could not rename %s: %s", directory, exc)
        return directory


def cleanup_tracks(paths: List[Optional[str]]) -> int:
    """Delete the raw captures and report how many bytes that freed.

    They are large — measured at 777 MB per hour of meeting against 34 MB for the
    mixed m4a — and once both have been transcribed and mixed there is nothing
    left in them that the folder does not already hold.
    """
    if os.environ.get("A2T_KEEP_RAW_TRACKS"):
        return 0

    freed = 0
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        try:
            freed += os.path.getsize(path)
            os.remove(path)
        except OSError as exc:
            logger.warning("could not remove %s: %s", path, exc)
    return freed


def srt_segments(merged: List[Dict]) -> List[Dict]:
    """Segments for SRT output, with the speaker carried into the cue text."""
    out = []
    for seg in merged:
        speaker = seg.get("speaker") or ""
        text = seg.get("text", "")
        out.append({**seg, "text": f"[{speaker}] {text}".strip() if speaker else text})
    return out


def notify(title: str, message: str) -> None:
    """Best-effort macOS notification. Never let this break the pipeline."""
    if os.environ.get("A2T_NO_NOTIFY"):
        return
    try:
        subprocess.run(
            [
                "osascript", "-e",
                f'display notification {_applescript_quote(message)} '
                f'with title {_applescript_quote(title)}',
            ],
            capture_output=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("notification failed: %s", exc)


def _applescript_quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def transcribe_track(
    transcriber,
    path: Optional[str],
    model: str,
    language: Optional[str],
    glossary: Optional[Dict[str, str]],
    on_progress=None,
    initial_prompt: Optional[str] = None,
) -> tuple:
    """Transcribe one side. A missing or unreadable track yields nothing."""
    if not path or not os.path.exists(path):
        return [], None
    try:
        _text, segments, detected = transcriber.transcribe(
            path,
            model_name=model,
            language=language,
            glossary=glossary,
            on_progress=on_progress,
            initial_prompt=initial_prompt,
        )
        return segments, detected
    except Exception as exc:
        logger.warning("transcribing %s failed: %s", path, exc)
        return [], None


def process_meeting(
    directory: str,
    them_path: Optional[str],
    me_path: Optional[str],
    transcriber,
    provider=None,
    recorder=None,
    model: str = "large-v3-turbo",
    language: Optional[str] = None,
    glossary: Optional[Dict[str, str]] = None,
    target_lang: Optional[str] = "vi",
    meeting_context: str = "general",
    meeting_kind: str = "auto",
    context: Optional[str] = None,
    on_status: Optional[Callable[[str], None]] = None,
) -> dict:
    """Turn a finished recording into a readable folder.

    Returns a report describing what was produced and what, if anything, failed.
    """

    def status(message: str) -> None:
        logger.info("%s: %s", os.path.basename(directory), message)
        if on_status:
            on_status(message)

    report = {
        "directory": directory,
        "transcript_path": None,
        "srt_path": None,
        "summary_path": None,
        "original_summary_path": None,
        "audio_path": None,
        "segments": 0,
        "language": None,
        "target_lang": target_lang,
        "title": None,
        "kind": None,
        "summary_error": None,
        "translate_error": None,
        "freed_bytes": 0,
        "has_speech": False,
        "duplicate_tracks": False,
    }

    status("đang nhận dạng tiếng nói")
    # The context reaches Whisper as well, which is where mangled product names
    # and people's names have to be stopped — a summary cannot recover a name
    # the recogniser never wrote down.
    hint = context_store.asr_hint(context)
    them_segments, them_lang = transcribe_track(
        transcriber, them_path, model, language, glossary, initial_prompt=hint
    )
    me_segments, me_lang = transcribe_track(
        transcriber, me_path, model, language, glossary, initial_prompt=hint
    )

    # A tail of silence makes Whisper emit long runs of a single character.
    them_segments = drop_degenerate_segments(them_segments)
    me_segments = drop_degenerate_segments(me_segments)

    offset = alignment_offset(audio_duration(them_path), audio_duration(me_path))
    if offset:
        status(f"bù lệch mic {offset:+.1f}s")
    me_segments = shift_segments(me_segments, offset)

    # Without headphones the microphone hears the whole meeting off the
    # speakers. The two tracks then carry the same conversation and hold no
    # speaker information at all, so labelling them would double the transcript
    # and attribute every remote participant to the user as well.
    if tracks_are_duplicates(me_segments, them_segments):
        overlap = content_overlap(me_segments, them_segments)
        status(f"mic trùng {overlap:.0%} với loa — dùng một track, bỏ nhãn người nói")
        report["duplicate_tracks"] = True
        merged = [{**s, "speaker": ""} for s in them_segments]
    else:
        before = len(me_segments)
        me_segments = drop_echo_segments(me_segments, them_segments)
        if before != len(me_segments):
            status(f"bỏ {before - len(me_segments)} đoạn vọng từ loa")
        merged = merge_speaker_segments(me_segments, them_segments)
    report["segments"] = len(merged)
    report["language"] = them_lang or me_lang
    report["has_speech"] = bool(merged)

    transcript = format_labelled_transcript(merged)
    transcript_path = os.path.join(directory, "transcript.txt")
    _write(transcript_path, transcript)
    report["transcript_path"] = transcript_path

    srt_path = os.path.join(directory, "transcript.srt")
    _write(srt_path, generate_srt(srt_segments(merged)))
    report["srt_path"] = srt_path

    if recorder is not None:
        status("đang trộn file âm thanh")
        report["audio_path"] = recorder.mix(
            them_path, me_path, os.path.join(directory, "meeting.m4a"), me_offset=offset
        )

    if not merged:
        _write_followup_note(directory)
        status("không phát hiện tiếng nói")
        notify("Audio2Text", "Bản ghi không có tiếng nói nào.")
        return report

    # The raw tracks have now been transcribed and mixed; nothing in them is not
    # already in the folder, and they are twenty times the size of the mixdown.
    if report["audio_path"] and report["segments"]:
        report["freed_bytes"] = cleanup_tracks([them_path, me_path])

    if provider is None or not provider.is_available():
        _write_followup_note(directory)
        report["summary_error"] = "no LLM provider available"
        status("bỏ qua tóm tắt — không có LLM")
        notify("Audio2Text", f"Đã có biên bản ({len(merged)} đoạn). Chưa tóm tắt được.")
        return report

    source_lang = report["language"]

    # What kind of meeting this was decides the shape of the summary. A feedback
    # meeting summarised as a weekly sync loses exactly the details a fix needs.
    if meeting_kind and meeting_kind != "auto":
        kind = meeting_kind
    else:
        status("đang nhận diện loại cuộc họp")
        kind = kinds.classify(provider, transcript, model=None)
    report["kind"] = kind
    status(f"loại cuộc họp: {kind}")

    status("đang tóm tắt")
    summary = None
    preamble = (
        (SUMMARY_INSTRUCTION_UNLABELLED if report["duplicate_tracks"]
         else SUMMARY_INSTRUCTION)
        + context_store.summary_hint(context)
        + roster_hint(glossary)
        + kinds.summary_format(kind)
    )
    try:
        summary = Summarizer(provider).summarize(
            preamble + transcript,
            source_lang=source_lang,
        ).text
    except Exception as exc:
        # The transcript is already safe on disk; say what broke and stop.
        logger.warning("summarisation failed: %s", exc)
        report["summary_error"] = str(exc)

    if summary is not None:
        # Summarise in the language spoken, then translate. Asking for both at
        # once costs fidelity: the model paraphrases across the language boundary
        # and details go missing.
        translated = None
        if target_lang and source_lang and target_lang != source_lang:
            status(f"đang dịch sang {target_lang}")
            try:
                translated = Translator(provider).translate(
                    summary,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    meeting_context=meeting_context,
                    glossary=glossary,
                    extra_context=context,
                ).text
            except Exception as exc:
                logger.warning("translation failed: %s", exc)
                report["translate_error"] = str(exc)

        if translated:
            # The reader's language goes in the file they will open.
            _write(os.path.join(directory, "summary.md"), translated)
            _write(os.path.join(directory, "summary.original.md"), summary)
            report["original_summary_path"] = os.path.join(directory, "summary.original.md")
        else:
            _write(os.path.join(directory, "summary.md"), summary)
        report["summary_path"] = os.path.join(directory, "summary.md")

        title = meeting_title(provider, transcript)
        if title:
            report["title"] = title
            directory = rename_meeting(directory, slugify(title))

    _write_followup_note(directory, report["title"])
    report["directory"] = directory
    for key in ("transcript_path", "srt_path", "summary_path",
                "original_summary_path", "audio_path"):
        if report[key]:
            report[key] = os.path.join(directory, os.path.basename(report[key]))

    # The kind is not recoverable by looking at the files, and the UI needs it
    # long after this process has gone.
    write_meta(directory, {
        "kind": report["kind"],
        "title": report["title"],
        "language": report["language"],
        "segments": report["segments"],
    })

    if report["summary_error"]:
        notify("Audio2Text", "Đã có biên bản, nhưng tóm tắt thất bại.")
    elif report["translate_error"]:
        notify("Audio2Text", "Đã tóm tắt, nhưng chưa dịch được.")
    else:
        status("xong")
        notify("Audio2Text", f"Biên bản và tóm tắt đã sẵn sàng ({len(merged)} đoạn).")

    return report


META_FILE = "meta.json"


def write_meta(directory: str, meta: dict) -> Optional[str]:
    """Record what cannot be read back off the other files. Never raises."""
    path = os.path.join(directory, META_FILE)
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(meta, handle, ensure_ascii=False, indent=2)
        return path
    except OSError as exc:
        logger.warning("could not write %s: %s", path, exc)
        return None


def read_meta(directory: str) -> dict:
    """What write_meta stored, or an empty dict for meetings recorded before it."""
    try:
        with open(os.path.join(directory, META_FILE), encoding="utf-8") as handle:
            meta = json.load(handle)
        return meta if isinstance(meta, dict) else {}
    except (OSError, ValueError):
        return {}


def meeting_title(provider, transcript: str) -> Optional[str]:
    """Ask for a short title. Returns None rather than failing the pipeline."""
    try:
        response = provider.generate(
            TITLE_INSTRUCTION + transcript[:TITLE_SAMPLE_CHARS],
            system_prompt=TITLE_SYSTEM,
        )
    except Exception as exc:
        logger.warning("could not name the meeting: %s", exc)
        return None

    title = (response.text or "").strip().strip('"').splitlines()[0] if response.text else ""
    return title.strip() or None


def _write_followup_note(directory: str, title: Optional[str] = None) -> None:
    _write(
        os.path.join(directory, "CLAUDE.md"),
        FOLLOWUP_NOTE.format(
            name=title or os.path.basename(directory), me=ME_LABEL, them=THEM_LABEL
        ),
    )


def _write(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content or "")
