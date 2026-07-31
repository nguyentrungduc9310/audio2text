"""Record a meeting from both sides at once.

The system-audio tap hears the other participants but never the user: their
microphone input does not pass through the output mix. So a meeting is two
captures running side by side —

    a2t-record  →  them.wav   what came out of the speakers
    ffmpeg      →  me.wav     what went into the microphone

which costs nothing extra and hands back something a single mixed recording
cannot: who said what. The two tracks carry their own speaker labels, so the
transcript can be attributed without a diarisation model.
"""

import json
import logging
import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

HELPER_RELATIVE_PATH = os.path.join("desktop", "recorder", "build", "a2t-record")

DEFAULT_MEETINGS_DIR = "~/Meetings"

ME_LABEL = "Tôi"
THEM_LABEL = "Họ"


# --- pure helpers -----------------------------------------------------------


def meeting_dir_name(when: datetime) -> str:
    return when.strftime("%Y-%m-%d-%H%M")


def unique_dir(base: str, name: str) -> str:
    """Two meetings inside the same minute must not overwrite each other."""
    candidate = os.path.join(base, name)
    if not os.path.exists(candidate):
        return candidate
    for suffix in range(2, 100):
        candidate = os.path.join(base, f"{name}-{suffix}")
        if not os.path.exists(candidate):
            return candidate
    raise RuntimeError(f"cannot find a free directory name under {base}")


def parse_event(line: str) -> Optional[dict]:
    """Decode one JSON line from the helper, ignoring anything unparseable."""
    line = (line or "").strip()
    if not line:
        return None
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return None
    return event if isinstance(event, dict) else None


def resolve_input_index(ffmpeg_output: str, device_name: str) -> Optional[str]:
    """Map a CoreAudio device name onto the index ffmpeg currently gives it.

    Indexes move whenever a phone or a headset shows up, so the name from
    CoreAudio is the stable identifier and this is the lookup.
    """
    if not device_name:
        return None

    audio_section = False
    fallback = None
    for line in ffmpeg_output.splitlines():
        if "AVFoundation audio devices" in line:
            audio_section = True
            continue
        if "AVFoundation video devices" in line:
            audio_section = False
            continue
        if not audio_section:
            continue
        match = re.search(r"\[(\d+)\]\s+(.+?)\s*$", line)
        if not match:
            continue
        index, name = match.group(1), match.group(2).strip()
        if name == device_name:
            return index
        if fallback is None:
            fallback = index

    return fallback


# ffmpeg needs about three seconds to open the input device. Anything much
# larger is not a start lag, it is a capture that died partway through.
MAX_PLAUSIBLE_OFFSET = 15.0


def alignment_offset(them_seconds: Optional[float], me_seconds: Optional[float]) -> float:
    """Seconds to add to the microphone's timestamps so both tracks line up.

    The two captures do not start together: ffmpeg has to open the input device,
    the tap has to be created. They are stopped together, so whichever file is
    shorter started later and the difference in duration is that lag.

    That reasoning only holds if both ran to the end. On a real 33-minute
    meeting ffmpeg stopped early, the files differed by 230 seconds, and every
    microphone segment was shifted almost four minutes into the meeting —
    which also stopped the echo filter from matching anything. An implausible
    difference now means "unknown", not "a very late start".
    """
    if not them_seconds or not me_seconds:
        return 0.0
    offset = float(them_seconds) - float(me_seconds)
    if abs(offset) > MAX_PLAUSIBLE_OFFSET:
        logger.warning(
            "track lengths differ by %.0fs — too much for a start lag, so not "
            "shifting; one capture probably ended early", offset,
        )
        return 0.0
    return offset


def _ngrams(text: str, size: int = 4) -> set:
    text = re.sub(r"\s", "", text or "")
    return {text[i:i + size] for i in range(len(text) - size + 1)}


def content_overlap(mine: List[Dict], theirs: List[Dict]) -> float:
    """How much of the microphone's text also appears on the tap, 0 to 1."""
    mic = _ngrams(" ".join(s.get("text", "") for s in mine or []))
    tap = _ngrams(" ".join(s.get("text", "") for s in theirs or []))
    if not mic or not tap:
        return 0.0
    return len(mic & tap) / len(mic)


def tracks_are_duplicates(
    mine: List[Dict],
    theirs: List[Dict],
    threshold: float = 0.5,
    min_segments: int = 8,
) -> bool:
    """Whether the microphone just re-recorded what came out of the speakers.

    Without headphones it hears the whole meeting, so both tracks carry the same
    conversation and there is no speaker information in the pair at all. Trying
    to label them anyway produces a transcript of double the length in which
    every remote participant is also attributed to the user.

    Measured on a real 33-minute Teams call with no headphones: 73% of the
    microphone's 4-grams also appeared on the tap. With headphones the two
    tracks share only common turns of phrase.
    """
    if len(mine or []) < min_segments or len(theirs or []) < min_segments:
        return False
    return content_overlap(mine, theirs) >= threshold


def shift_segments(segments: List[Dict], offset: float) -> List[Dict]:
    """Move segments along the timeline, never past zero."""
    if not offset:
        return list(segments or [])
    shifted = []
    for seg in segments or []:
        start = max(0.0, float(seg.get("start", 0.0)) + offset)
        end = max(start, float(seg.get("end", 0.0)) + offset)
        shifted.append({**seg, "start": start, "end": end})
    return shifted


def audio_duration(path: Optional[str]) -> Optional[float]:
    """Length of an audio file in seconds, or None if it cannot be read."""
    if not path or not os.path.exists(path):
        return None
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                path,
            ],
            capture_output=True, text=True, timeout=30,
        )
        return float(result.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def is_degenerate(text: str, min_length: int = 12, max_distinct: int = 2) -> bool:
    """True for the runs of one repeated character Whisper emits on silence.

    A tail of silence reliably produces something like a line of "・" or "...".
    It is not speech, it inflates the transcript, and it costs summary tokens.
    Only near-single-character runs qualify, so real short replies are safe.
    """
    stripped = re.sub(r"\s", "", text or "")
    if len(stripped) < min_length:
        return False
    return len(set(stripped)) <= max_distinct


def drop_degenerate_segments(segments: List[Dict]) -> List[Dict]:
    return [s for s in (segments or []) if not is_degenerate(s.get("text", ""))]


def _normalise(text: str) -> str:
    return re.sub(r"[^\w\s]", "", (text or "").lower()).strip()


def _overlaps(a: Dict, b: Dict, tolerance: float) -> bool:
    a_start, a_end = float(a.get("start", 0)), float(a.get("end", 0))
    b_start, b_end = float(b.get("start", 0)), float(b.get("end", 0))
    return a_start - tolerance <= b_end and b_start - tolerance <= a_end


MIN_ECHO_LENGTH = 8


def drop_echo_segments(
    mine: List[Dict],
    theirs: List[Dict],
    containment: float = 0.5,
    tolerance: float = 6.0,
) -> List[Dict]:
    """Remove far-side speech that leaked into the microphone.

    Unless the user is on headphones, the laptop speakers play the other
    participants straight back into the microphone. Both tracks then transcribe
    the same sentence, and the far side ends up attributed to the user as well
    as to themselves.

    Comparing segments pairwise does not work. The two tracks are separate
    recognitions of differently-degraded audio, and Whisper splits them in
    completely different places: on a real meeting one track's segment covered
    four of the other's, and pairwise similarity across the whole file had a
    median of 0.12 while being the same conversation throughout.

    So compare each microphone segment against everything the tap heard *near
    it in time*, by shared character n-grams. Where the segments fall does not
    matter then, only whether the words were already captured.

    This is the second line of defence, not the first. On that same meeting it
    still only matched 4% of segments, because the two tracks were not aligned
    by any constant offset — dropped frames stretch one timeline against the
    other, so nothing time-based can be trusted. Wholesale duplication is caught
    by tracks_are_duplicates(), which compares content and ignores time
    entirely. This handles the narrower case of partial bleed.
    """
    if not mine or not theirs:
        return list(mine or [])

    kept = []
    for segment in mine:
        text = re.sub(r"\s", "", segment.get("text", "") or "")
        if not text:
            continue
        grams = _ngrams(text, 3)
        # Too short to judge: "はい" says nothing about where it came from.
        if len(text) < MIN_ECHO_LENGTH or not grams:
            kept.append(segment)
            continue

        nearby = " ".join(
            other.get("text", "") for other in theirs
            if _overlaps(segment, other, tolerance)
        )
        if not nearby:
            kept.append(segment)
            continue

        if len(grams & _ngrams(nearby, 3)) / len(grams) < containment:
            kept.append(segment)
    return kept


def merge_speaker_segments(
    mine: List[Dict],
    theirs: List[Dict],
    me_label: str = ME_LABEL,
    them_label: str = THEM_LABEL,
) -> List[Dict]:
    """Interleave two transcripts into one timeline, each line attributed."""
    combined = []
    for seg in mine or []:
        combined.append({**seg, "speaker": me_label})
    for seg in theirs or []:
        combined.append({**seg, "speaker": them_label})
    combined.sort(key=lambda s: (float(s.get("start", 0.0)), s.get("speaker", "")))
    return combined


def format_labelled_transcript(segments: List[Dict]) -> str:
    """Render attributed segments, collapsing consecutive lines per speaker."""
    lines = []
    current_speaker = None
    buffer: List[str] = []

    def flush():
        if not buffer:
            return
        body = " ".join(buffer)
        # No speaker means the tracks held no speaker information; an empty
        # "[] " prefix would only look like a bug.
        lines.append(f"[{current_speaker}] {body}" if current_speaker else body)

    for seg in segments:
        speaker = seg.get("speaker") or ""
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        if speaker != current_speaker:
            flush()
            buffer = []
            current_speaker = speaker
        buffer.append(text)

    flush()
    return "\n".join(lines)


class CallDetector:
    """Turns a stream of "is a call happening" samples into start/stop decisions.

    Both thresholds exist to stop the recorder flapping: a call has to hold the
    microphone for a while before it counts, and a brief mute or device switch
    mid-meeting must not end the recording.
    """

    def __init__(self, start_after: float = 20.0, stop_after: float = 45.0):
        self.start_after = start_after
        self.stop_after = stop_after
        self.recording = False
        self._in_call_since: Optional[float] = None
        self._idle_since: Optional[float] = None

    def update(self, in_call: bool, now: float) -> Optional[str]:
        """Feed one sample. Returns 'start', 'stop' or None."""
        if in_call:
            self._idle_since = None
            if self._in_call_since is None:
                self._in_call_since = now
            if not self.recording and (now - self._in_call_since) >= self.start_after:
                self.recording = True
                return "start"
        else:
            self._in_call_since = None
            if self._idle_since is None:
                self._idle_since = now
            if self.recording and (now - self._idle_since) >= self.stop_after:
                self.recording = False
                return "stop"
        return None


# --- process orchestration --------------------------------------------------


@dataclass
class MeetingSession:
    directory: str
    started_at: float
    them_path: str
    me_path: str
    helper: Optional[subprocess.Popen] = None
    mic: Optional[subprocess.Popen] = None
    events: List[dict] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return time.time() - self.started_at


class MeetingRecorder:

    def __init__(self, helper_path: Optional[str] = None, base_dir: Optional[str] = None):
        self.helper_path = helper_path or self._default_helper_path()
        self.base_dir = os.path.expanduser(
            base_dir or os.environ.get("A2T_MEETINGS_DIR", DEFAULT_MEETINGS_DIR)
        )
        self.session: Optional[MeetingSession] = None

    @staticmethod
    def _default_helper_path() -> str:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(root, HELPER_RELATIVE_PATH)

    def is_available(self) -> bool:
        return (
            os.path.isfile(self.helper_path)
            and os.access(self.helper_path, os.X_OK)
            and shutil.which("ffmpeg") is not None
        )

    def unavailable_reason(self) -> Optional[str]:
        if not os.path.isfile(self.helper_path):
            return f"recorder helper not built — run ./setup.sh (expected at {self.helper_path})"
        if not os.access(self.helper_path, os.X_OK):
            return f"recorder helper is not executable: {self.helper_path}"
        if shutil.which("ffmpeg") is None:
            return "ffmpeg is not installed"
        return None

    @property
    def is_recording(self) -> bool:
        return self.session is not None

    def probe(self) -> dict:
        """Ask the helper whether a call is in progress right now."""
        if not os.path.isfile(self.helper_path):
            return {"in_call": False, "available": False}
        try:
            result = subprocess.run(
                [self.helper_path, "probe"],
                capture_output=True, text=True, timeout=10,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("probe failed: %s", exc)
            return {"in_call": False, "available": False}

        event = parse_event(result.stdout) or {}
        event["available"] = True
        return event

    def default_input_name(self) -> Optional[str]:
        try:
            result = subprocess.run(
                [self.helper_path, "devices"],
                capture_output=True, text=True, timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        event = parse_event(result.stdout) or {}
        return event.get("default_input") or None

    def _mic_index(self) -> Optional[str]:
        name = self.default_input_name()
        listing = subprocess.run(
            ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True, text=True, timeout=20,
        )
        # ffmpeg writes the device list to stderr and exits non-zero; that is
        # its normal behaviour for a listing, not a failure.
        return resolve_input_index(listing.stderr, name or "")

    def start(self) -> dict:
        if self.session is not None:
            raise RuntimeError("a recording is already running")

        reason = self.unavailable_reason()
        if reason:
            raise RuntimeError(reason)

        os.makedirs(self.base_dir, exist_ok=True)
        directory = unique_dir(self.base_dir, meeting_dir_name(datetime.now()))
        os.makedirs(directory, exist_ok=True)

        them_path = os.path.join(directory, "them.wav")
        me_path = os.path.join(directory, "me.wav")

        # Resolve the microphone before anything is capturing. Enumerating
        # devices costs a couple of seconds, and doing it between the two spawns
        # left the microphone trailing the tap by that much — enough to hand
        # lines to the wrong speaker.
        index = self._mic_index()
        if index is None:
            logger.warning("no microphone found — recording the far side only")

        started_at = time.time()

        helper = subprocess.Popen(
            [self.helper_path, "record", "--output", them_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )

        mic = None
        if index is not None:
            mic = subprocess.Popen(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "avfoundation", "-i", f":{index}",
                    "-ac", "1", "-ar", "48000", "-y", me_path,
                ],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE, text=True,
            )

        self.session = MeetingSession(
            directory=directory,
            started_at=started_at,
            them_path=them_path,
            me_path=me_path,
            helper=helper,
            mic=mic,
        )

        logger.info("Recording into %s (mic index %s)", directory, index)
        return {
            "directory": directory,
            "them_path": them_path,
            "me_path": me_path if mic else None,
            "mic_index": index,
        }

    def stop(self) -> dict:
        if self.session is None:
            raise RuntimeError("no recording is running")

        session = self.session
        self.session = None

        if session.helper and session.helper.poll() is None:
            session.helper.send_signal(signal.SIGTERM)
        if session.mic and session.mic.poll() is None:
            # ffmpeg finalises the container on SIGINT; SIGTERM can truncate it.
            session.mic.send_signal(signal.SIGINT)

        helper_events = []
        if session.helper:
            try:
                stdout, _ = session.helper.communicate(timeout=30)
                helper_events = [e for e in (parse_event(l) for l in stdout.splitlines()) if e]
            except subprocess.TimeoutExpired:
                session.helper.kill()
                logger.warning("recorder helper did not exit; killed")

        if session.mic:
            try:
                session.mic.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                session.mic.kill()
                logger.warning("ffmpeg did not exit; killed")

        stopped = next((e for e in helper_events if e.get("event") == "stopped"), {})
        result = {
            "directory": session.directory,
            "duration": session.duration,
            "them_path": session.them_path if os.path.exists(session.them_path) else None,
            "me_path": session.me_path if os.path.exists(session.me_path) else None,
            "them_seconds": stopped.get("seconds"),
            "them_silent": stopped.get("silent"),
            "events": helper_events,
        }
        logger.info(
            "Stopped recording %s — %.1fs, far side %s",
            session.directory, result["duration"],
            "silent" if stopped.get("silent") else "captured",
        )
        return result

    def mix(
        self,
        them_path: Optional[str],
        me_path: Optional[str],
        output: str,
        me_offset: float = 0.0,
    ) -> Optional[str]:
        """Produce one archival file from whichever tracks exist.

        `me_offset` delays the microphone to undo ffmpeg's device-open lag, so
        the archived audio matches the transcript rather than running ahead of it.
        """
        inputs = [p for p in (them_path, me_path) if p and os.path.exists(p)]
        if not inputs:
            return None

        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        for path in inputs:
            cmd += ["-i", path]

        if len(inputs) > 1:
            delay_ms = int(max(0.0, me_offset) * 1000)
            if delay_ms:
                cmd += [
                    "-filter_complex",
                    f"[1:a]adelay={delay_ms}:all=1[m];"
                    f"[0:a][m]amix=inputs=2:duration=longest:normalize=0",
                ]
            else:
                cmd += [
                    "-filter_complex",
                    f"amix=inputs={len(inputs)}:duration=longest:normalize=0",
                ]
        cmd += ["-c:a", "aac", "-b:a", "96k", output]

        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=600)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            logger.warning("mixdown failed: %s", exc)
            return None
        return output
