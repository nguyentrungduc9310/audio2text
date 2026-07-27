import pytest

from core.asr_backend import ASRBackend
from core.transcriber import Transcriber


class FakeBackend(ASRBackend):
    """Replays a canned segment list and records the options it was handed."""

    kind = "fake"

    def __init__(self, segments, language="ja", duration=None):
        super().__init__()
        self.segments = segments
        self.language = language
        self.duration = duration
        self.seen_options = None
        self.seen_model = None

    def transcribe(self, audio_path, model_name, options, on_progress=None):
        self.seen_options = options
        self.seen_model = model_name

        options.detected_language = self.language
        options.duration = self.duration

        return iter(list(self.segments)), None


@pytest.fixture
def transcriber_with(monkeypatch):
    def build(backend):
        t = Transcriber()
        monkeypatch.setattr(t.manager, "_backend", backend, raising=False)
        return t

    return build


class TestTranscribe:

    def test_japanese_text_is_joined_without_spaces(self, transcriber_with):
        backend = FakeBackend([
            {"start": 0.0, "end": 1.0, "text": " 前回の議事録の"},
            {"start": 1.0, "end": 2.0, "text": " 確認から始めます。"},
        ])

        text, segments, language = transcriber_with(backend).transcribe("a.wav")

        assert text == "前回の議事録の確認から始めます。"
        assert language == "ja"
        assert [s["text"] for s in segments] == ["前回の議事録の", "確認から始めます。"]

    def test_backwards_segments_are_pushed_forward(self, transcriber_with):
        backend = FakeBackend([
            {"start": 598.0, "end": 600.0, "text": "first"},
            {"start": 570.0, "end": 576.4, "text": "second"},
        ], language="en")

        _text, segments, _language = transcriber_with(backend).transcribe("a.wav")

        assert segments[1]["start"] >= segments[0]["end"]
        assert segments[1]["end"] >= segments[1]["start"]

    def test_blank_segments_never_reach_the_caller(self, transcriber_with):
        backend = FakeBackend([
            {"start": 0.0, "end": 1.0, "text": "  "},
            {"start": 1.0, "end": 2.0, "text": " ok"},
        ], language="en")

        seen = []
        text, segments, _ = transcriber_with(backend).transcribe(
            "a.wav", on_segment=seen.append
        )

        assert text == "ok"
        assert len(segments) == 1
        assert len(seen) == 1

    def test_glossary_becomes_hotwords(self, transcriber_with):
        # hotwords rather than initial_prompt: faster-whisper re-applies hotwords
        # to every window, so the terms survive past the first 30 seconds.
        backend = FakeBackend([])

        transcriber_with(backend).transcribe("a.wav", glossary={"キャンペーン": "chiến dịch"})

        assert "キャンペーン" in backend.seen_options.hotwords

    def test_initial_prompt_and_glossary_travel_separately(self, transcriber_with):
        backend = FakeBackend([])

        transcriber_with(backend).transcribe(
            "a.wav", glossary={"キャンペーン": "bar"}, initial_prompt="custom"
        )

        assert backend.seen_options.initial_prompt == "custom"
        assert "キャンペーン" in backend.seen_options.hotwords

    def test_glossary_terms_are_repaired_in_the_output(self, transcriber_with):
        backend = FakeBackend([
            {"start": 0.0, "end": 1.0, "text": "新製品のキャンポーンについて"},
        ])

        text, segments, _ = transcriber_with(backend).transcribe(
            "a.wav", glossary={"キャンペーン": "chiến dịch"}
        )

        assert text == "新製品のキャンペーンについて"
        assert segments[0]["text"] == "新製品のキャンペーンについて"

    def test_glossary_repair_can_be_switched_off(self, transcriber_with):
        backend = FakeBackend([
            {"start": 0.0, "end": 1.0, "text": "新製品のキャンポーンについて"},
        ])

        text, _segments, _ = transcriber_with(backend).transcribe(
            "a.wav", glossary={"キャンペーン": "x"}, repair_glossary=False
        )

        assert "キャンポーン" in text

    def test_conditioning_on_previous_text_is_off_by_default(self, transcriber_with):
        # Leaving this on is the main source of Whisper's Japanese repetition loops.
        backend = FakeBackend([])

        transcriber_with(backend).transcribe("a.wav")

        assert backend.seen_options.condition_on_previous_text is False

    def test_language_is_forwarded(self, transcriber_with):
        backend = FakeBackend([])

        transcriber_with(backend).transcribe("a.wav", language="ja")

        assert backend.seen_options.language == "ja"

    def test_progress_is_derived_from_timestamps_for_streaming_backends(self, transcriber_with):
        backend = FakeBackend([
            {"start": 0.0, "end": 5.0, "text": "a"},
            {"start": 5.0, "end": 10.0, "text": "b"},
        ], language="en", duration=10.0)

        reported = []
        transcriber_with(backend).transcribe("a.wav", on_progress=reported.append)

        assert reported == [0.5, 1.0]

    def test_progress_never_exceeds_one(self, transcriber_with):
        backend = FakeBackend([
            {"start": 0.0, "end": 99.0, "text": "a"},
        ], language="en", duration=10.0)

        reported = []
        transcriber_with(backend).transcribe("a.wav", on_progress=reported.append)

        assert reported == [1.0]
