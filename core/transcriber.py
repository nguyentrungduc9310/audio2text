import logging

from core.asr_backend import (
    DEFAULT_MODEL,
    TranscribeOptions,
    build_initial_prompt,
    join_transcript,
)
from core.glossary_repair import repair_segments
from core.model_manager import ModelManager

logger = logging.getLogger(__name__)


class Transcriber:

    def __init__(self):

        self.manager = ModelManager()

    @property
    def backend_kind(self):
        return self.manager.backend_kind

    def transcribe(
        self,
        audio_file,
        model_name=DEFAULT_MODEL,
        vad_filter=True,
        on_progress=None,
        on_segment=None,
        language=None,
        glossary=None,
        initial_prompt=None,
        beam_size=5,
        condition_on_previous_text=False,
        batch_size=0,
        repair_glossary=True,
    ):
        """Transcribe a whole file.

        Both backends stream long audio internally, so there is no pre-chunking
        here: splitting the file duplicated ~30s of speech at every seam and
        emitted timestamps that ran backwards.
        """

        options = TranscribeOptions(
            language=language,
            vad_filter=vad_filter,
            beam_size=beam_size,
            initial_prompt=initial_prompt,
            hotwords=build_initial_prompt(glossary),
            condition_on_previous_text=condition_on_previous_text,
            batch_size=batch_size,
        )

        backend = self.manager.backend

        logger.info(
            "Transcribing '%s' — backend=%s model=%s language=%s",
            audio_file,
            backend.kind,
            model_name,
            language or "auto",
        )

        # MLX reports progress through the backend hook; CT2 streams segments and
        # we derive progress from their timestamps instead.
        backend_progress = on_progress if backend.kind == "mlx" else None

        stream, _info = backend.transcribe(
            audio_file, model_name, options, on_progress=backend_progress
        )

        segments = []
        last_end = 0.0

        for seg in stream:
            text = seg["text"].strip()

            if not text:
                continue

            # Guard the SRT timeline: a segment must never start before the
            # previous one ended.
            start = max(float(seg["start"]), last_end)
            end = max(float(seg["end"]), start)
            last_end = end

            entry = {"start": start, "end": end, "text": text}
            segments.append(entry)

            if on_segment:
                on_segment(entry)

            if on_progress and backend_progress is None and options.duration:
                on_progress(min(end / options.duration, 1.0))

        language = options.detected_language

        if repair_glossary and glossary:
            repairs = repair_segments(segments, list(glossary.keys()))

            if repairs:
                logger.info("Glossary repair corrected %d term(s)", repairs)

        text = join_transcript((s["text"] for s in segments), language)

        logger.info(
            "Transcription complete — language=%s, segments=%d, chars=%d",
            language,
            len(segments),
            len(text),
        )

        return text, segments, language
