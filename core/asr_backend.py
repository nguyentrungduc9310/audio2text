"""ASR backends.

Two implementations of the same interface:

- ``CT2Backend``  — CTranslate2 / faster-whisper. Runs everywhere, CPU-only on Mac
  (CTranslate2 has no Metal support), streams segments as they are decoded.
- ``MLXBackend``  — mlx-whisper. Apple Silicon GPU. Roughly 8x faster than CT2 on
  the same machine, but returns the whole transcript in one go.

``resolve_backend()`` picks MLX on Apple Silicon when it is installed and falls back
to CT2 everywhere else. Set ``ASR_BACKEND=ct2`` to force the portable path.
"""

import logging
import os
import platform
import re
import threading
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


# Short names the UI/API speak, mapped to the repo each backend needs.
# "ct2" entries without a slash are resolved by faster-whisper's own alias table.
MODEL_ALIASES = {
    "tiny": {"ct2": "tiny", "mlx": "mlx-community/whisper-tiny"},
    "base": {"ct2": "base", "mlx": "mlx-community/whisper-base-mlx"},
    "small": {"ct2": "small", "mlx": "mlx-community/whisper-small-mlx"},
    "medium": {"ct2": "medium", "mlx": "mlx-community/whisper-medium-mlx"},
    "large-v3": {"ct2": "large-v3", "mlx": "mlx-community/whisper-large-v3-mlx"},
    "large-v3-turbo": {
        "ct2": "deepdml/faster-whisper-large-v3-turbo-ct2",
        "mlx": "mlx-community/whisper-large-v3-turbo",
    },
}

DEFAULT_MODEL = "large-v3-turbo"

# Languages written without spaces between words. Whisper emits one leading space
# per segment regardless of language, so joining these with " " corrupts the text
# ("確認から始め ます"). Korean is deliberately absent — it does use spaces.
NO_SPACE_LANGUAGES = {"ja", "zh", "yue", "th", "lo", "my", "km"}


def resolve_model_id(name, backend_kind):
    """Map a short model name to the repo id `backend_kind` expects.

    Anything containing "/" is treated as an explicit repo id and passed through.
    """
    if "/" in name:
        return name

    alias = MODEL_ALIASES.get(name)
    if alias is None:
        return name

    return alias.get(backend_kind, name)


def join_transcript(texts, language):
    """Join per-segment texts, respecting whether the script uses spaces."""
    parts = [t.strip() for t in texts if t and t.strip()]

    if language in NO_SPACE_LANGUAGES:
        return _strip_intra_script_spaces("".join(parts))

    return " ".join(parts)


# Kana and CJK ideographs. Spaces between two of these are Whisper artefacts.
_CJK_CHAR = r"[぀-ヿ㐀-䶿一-鿿]"

_CJK_SPACE_RE = re.compile(r"(?<=%s)[ 　]+(?=%s)" % (_CJK_CHAR, _CJK_CHAR))


def _strip_intra_script_spaces(text):
    """Drop spaces sitting between two CJK characters.

    The smaller Whisper models sprinkle spaces through Japanese output
    ("確認から始め ます"). Spaces bordering Latin text — "AI ツール" — are left
    alone, since those are usually intentional.
    """
    return _CJK_SPACE_RE.sub("", text)


def build_initial_prompt(glossary=None, extra=None):
    """Turn a glossary into a Whisper `initial_prompt`.

    Whisper conditions on this text, so listing domain terms measurably improves
    proper-noun accuracy (キャンポーン -> キャンペーン in our Japanese benchmark).
    Only the source-side terms matter here; the target side is for translation.
    """
    terms = []

    if glossary:
        for source, target in glossary.items():
            source = (source or "").strip()
            if source:
                terms.append(source)

    if extra:
        extra = extra.strip()
        if extra:
            terms.append(extra)

    if not terms:
        return None

    # Whisper only conditions on the last 224 tokens of the prompt, so keep it tight.
    prompt = "、".join(terms)
    return prompt[:800]


class ASRBackend(ABC):
    """Loads models and turns audio into segments."""

    kind = "?"

    def __init__(self):
        self._models = {}
        self._lock = threading.Lock()

    @abstractmethod
    def transcribe(self, audio_path, model_name, options, on_progress=None):
        """Yield segment dicts, then set `options.detected_language`.

        Returns a (generator, info) pair where info carries `duration` when the
        backend knows it up front.
        """

    def loaded_models(self):
        with self._lock:
            return list(self._models.keys())

    def unload_all(self):
        with self._lock:
            self._models.clear()


class TranscribeOptions:
    """Everything that varies per request."""

    def __init__(
        self,
        language=None,
        vad_filter=True,
        beam_size=5,
        initial_prompt=None,
        hotwords=None,
        condition_on_previous_text=False,
        batch_size=0,
    ):
        self.language = language
        self.vad_filter = vad_filter
        self.beam_size = beam_size
        self.initial_prompt = initial_prompt
        self.hotwords = hotwords
        self.condition_on_previous_text = condition_on_previous_text
        self.batch_size = batch_size

        # Filled in by the backend once it knows.
        self.detected_language = language
        self.duration = None


class CT2Backend(ASRBackend):
    """faster-whisper / CTranslate2. Portable, streams segments."""

    kind = "ct2"

    def __init__(self, compute_type="int8", cpu_threads=0, max_cached_models=2):
        super().__init__()
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.max_cached_models = max_cached_models
        self._order = []

    def _load(self, model_name):
        from faster_whisper import WhisperModel

        repo = resolve_model_id(model_name, self.kind)

        with self._lock:
            if model_name in self._models:
                self._order.remove(model_name)
                self._order.append(model_name)
                return self._models[model_name]

            logger.info("Loading CT2 model '%s' (%s)...", model_name, repo)

            model = WhisperModel(
                repo,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
            )

            self._models[model_name] = model
            self._order.append(model_name)

            while len(self._order) > self.max_cached_models:
                evicted = self._order.pop(0)
                self._models.pop(evicted, None)
                logger.info("Evicted cached model '%s'", evicted)

            return model

    def transcribe(self, audio_path, model_name, options, on_progress=None):
        model = self._load(model_name)

        kwargs = dict(
            language=options.language,
            beam_size=options.beam_size,
            vad_filter=options.vad_filter,
            initial_prompt=options.initial_prompt,
            # Unlike initial_prompt, faster-whisper re-applies hotwords to every
            # 30s window, so glossary terms keep steering the decoder all the way
            # through a long recording.
            hotwords=options.hotwords,
            condition_on_previous_text=options.condition_on_previous_text,
        )

        if options.batch_size and options.batch_size > 1:
            # Batching is faster but merges neighbouring speech into coarser
            # segments, which makes for worse subtitles. Opt-in only.
            from faster_whisper import BatchedInferencePipeline

            runner = BatchedInferencePipeline(model=model)
            kwargs["batch_size"] = options.batch_size
        else:
            runner = model

        segments, info = runner.transcribe(audio_path, **kwargs)

        options.duration = info.duration if info.duration and info.duration > 0 else None
        options.detected_language = info.language

        def generate():
            for seg in segments:
                yield {"start": seg.start, "end": seg.end, "text": seg.text}

        return generate(), info


class _ProgressBar:
    """Stands in for a tqdm bar so mlx-whisper's internal loop reports progress."""

    def __init__(self, on_fraction, total):
        self._on_fraction = on_fraction
        self._total = total or 0
        self._n = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, n=1):
        self._n += n
        if self._total and self._on_fraction:
            try:
                self._on_fraction(min(self._n / self._total, 1.0))
            except Exception:
                pass

    def close(self):
        pass


class _TqdmShim:
    """Stands in for the `tqdm` module object inside mlx_whisper.transcribe."""

    def __init__(self, on_fraction):
        self._on_fraction = on_fraction

    def tqdm(self, *args, **kwargs):
        return _ProgressBar(self._on_fraction, kwargs.get("total"))


# mlx-whisper transcribes a whole file in one blocking call, so the UI would sit
# empty until the end. Feeding it one window at a time restores live segments and
# re-applies the glossary prompt periodically. Boundaries always land in silence,
# so no word is cut in half.
WINDOW_TARGET_SECONDS = 120

# Meeting pauses are typically 0.5-2s; the faster-whisper default of 2000ms finds
# almost no boundaries in continuous speech.
_WINDOW_MIN_SILENCE_MS = 500
_WINDOW_SPEECH_PAD_MS = 200


def windows_from_speech(speech, total_samples, target_samples):
    """Place window boundaries in the silences between speech regions.

    `speech` is a list of {"start", "end"} sample ranges. The returned windows
    tile [0, total_samples) with no gaps and no overlap — a silence is a place to
    cut, never something to discard — so no audio is lost even if the detector is
    wrong. Returns [(start, end), ...] in samples.
    """
    whole = [(0, total_samples)]

    if total_samples <= 0:
        return []

    if len(speech) < 2 or target_samples <= 0:
        return whole

    cuts = []
    start = 0

    for current, following in zip(speech, speech[1:]):
        if current["end"] - start < target_samples:
            continue

        cut = (current["end"] + following["start"]) // 2

        if start < cut < total_samples:
            cuts.append(cut)
            start = cut

    bounds = [0] + cuts + [total_samples]

    return [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]


def plan_windows(audio, sample_rate, target_seconds=WINDOW_TARGET_SECONDS):
    """Split `audio` into contiguous windows that only ever break during silence."""
    total = len(audio)

    if total <= target_seconds * sample_rate:
        return [(0, total)]

    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        speech = get_speech_timestamps(audio, VadOptions(
            min_silence_duration_ms=_WINDOW_MIN_SILENCE_MS,
            speech_pad_ms=_WINDOW_SPEECH_PAD_MS,
        ))
    except Exception:
        logger.debug("Voice detection unavailable; transcribing in one pass",
                     exc_info=True)
        return [(0, total)]

    return windows_from_speech(speech, total, int(target_seconds * sample_rate))


class MLXBackend(ASRBackend):
    """mlx-whisper on the Apple Silicon GPU.

    Faster than CT2 by a wide margin. Long audio is fed in silence-aligned windows
    so segments stream out as they are decoded. Calls are serialised: there is one
    GPU, and the progress hook patches module state.
    """

    kind = "mlx"

    def __init__(self):
        super().__init__()
        self._gpu_lock = threading.Lock()

    def _run(self, audio, kwargs, on_fraction):
        import importlib

        import mlx_whisper

        # `mlx_whisper.transcribe` is the function, not the submodule of the same
        # name — `import mlx_whisper.transcribe as x` hands back the function and
        # the progress hook below would silently never install.
        mlx_transcribe = importlib.import_module("mlx_whisper.transcribe")

        with self._gpu_lock:
            original_tqdm = getattr(mlx_transcribe, "tqdm", None)
            patched = False

            if on_fraction is not None and original_tqdm is not None:
                try:
                    mlx_transcribe.tqdm = _TqdmShim(on_fraction)
                    patched = True
                except Exception:
                    logger.debug("Could not install MLX progress hook", exc_info=True)

            try:
                return mlx_whisper.transcribe(audio, **kwargs)
            finally:
                if patched:
                    mlx_transcribe.tqdm = original_tqdm

    def transcribe(self, audio_path, model_name, options, on_progress=None):
        from mlx_whisper.audio import SAMPLE_RATE, load_audio

        repo = resolve_model_id(model_name, self.kind)

        # mlx-whisper has no hotwords parameter, so glossary terms ride along in
        # the prompt. Whisper only conditions on the opening window of each call,
        # which is part of why the audio is windowed; core.glossary_repair mops up
        # whatever still slips through.
        prompt_parts = [p for p in (options.hotwords, options.initial_prompt) if p]
        prompt = "。".join(prompt_parts) if prompt_parts else None

        audio = load_audio(audio_path)
        total = len(audio)

        options.duration = total / SAMPLE_RATE

        windows = plan_windows(audio, SAMPLE_RATE)

        logger.info(
            "Transcribing with MLX model '%s' (%s) in %d window(s)",
            model_name, repo, len(windows),
        )

        def generate():
            language = options.language

            for start, end in windows:
                kwargs = dict(
                    path_or_hf_repo=repo,
                    language=language,
                    initial_prompt=prompt,
                    condition_on_previous_text=options.condition_on_previous_text,
                    verbose=None,
                )

                if options.vad_filter:
                    # No VAD filter in mlx-whisper; this is the closest thing —
                    # it drops segments that look like hallucinations over silence.
                    kwargs["hallucination_silence_threshold"] = 2.0

                def report(fraction, a=start, b=end):
                    if on_progress:
                        on_progress(min((a + fraction * (b - a)) / total, 1.0))

                result = self._run(audio[start:end], kwargs, report)

                # Detect once, then hold the language steady across windows.
                language = language or result.get("language")
                options.detected_language = language

                offset = start / SAMPLE_RATE

                for seg in result.get("segments") or []:
                    yield {
                        "start": seg.get("start", 0.0) + offset,
                        "end": seg.get("end", 0.0) + offset,
                        "text": seg.get("text", ""),
                    }

                if on_progress:
                    on_progress(min(end / total, 1.0))

        return generate(), None


def mlx_available():
    """True when mlx-whisper can actually run here (Apple Silicon + installed)."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False

    try:
        import mlx_whisper  # noqa: F401
    except Exception:
        return False

    return True


def resolve_backend(preferred=None, compute_type="int8", cpu_threads=0):
    """Pick a backend. `ASR_BACKEND` env var wins, then `preferred`, then autodetect."""
    choice = (preferred or os.environ.get("ASR_BACKEND") or "auto").lower()

    if choice == "mlx":
        if not mlx_available():
            raise RuntimeError(
                "ASR_BACKEND=mlx but mlx-whisper is unavailable "
                "(needs Apple Silicon and `pip install mlx-whisper`)"
            )
        return MLXBackend()

    if choice == "ct2":
        return CT2Backend(compute_type=compute_type, cpu_threads=cpu_threads)

    if mlx_available():
        logger.info("Using MLX backend (Apple Silicon GPU)")
        return MLXBackend()

    logger.info("Using CTranslate2 backend (compute_type=%s)", compute_type)
    return CT2Backend(compute_type=compute_type, cpu_threads=cpu_threads)
