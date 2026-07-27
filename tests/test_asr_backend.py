import importlib

import pytest

from core.asr_backend import (
    MODEL_ALIASES,
    _TqdmShim,
    build_initial_prompt,
    join_transcript,
    resolve_model_id,
)


class TestJoinTranscript:

    def test_japanese_segments_join_without_spaces(self):
        # Whisper prepends a space to every segment; joining those verbatim used
        # to produce "確認から始め ます".
        segments = [" 前回の議事録の", " 確認から始めます。"]

        assert join_transcript(segments, "ja") == "前回の議事録の確認から始めます。"

    def test_english_segments_keep_word_spacing(self):
        segments = [" Good morning.", " Let us begin."]

        assert join_transcript(segments, "en") == "Good morning. Let us begin."

    def test_korean_keeps_spaces_despite_being_cjk(self):
        assert join_transcript([" 안녕하세요", " 반갑습니다"], "ko") == "안녕하세요 반갑습니다"

    def test_blank_segments_are_dropped(self):
        assert join_transcript([" ", "", " 本日は"], "ja") == "本日は"

    def test_spaces_inside_japanese_output_are_removed(self):
        # The smaller models sprinkle spaces through their Japanese output.
        assert join_transcript(["確認から始め ます"], "ja") == "確認から始めます"

    def test_ideographic_spaces_are_removed_too(self):
        assert join_transcript(["確認から始め　ます"], "ja") == "確認から始めます"

    def test_spaces_around_latin_words_are_preserved(self):
        assert join_transcript(["AI ツール を使う"], "ja") == "AI ツールを使う"

    def test_unknown_language_falls_back_to_spaces(self):
        assert join_transcript(["a", "b"], None) == "a b"


class TestResolveModelId:

    def test_turbo_maps_to_a_different_repo_per_backend(self):
        ct2 = resolve_model_id("large-v3-turbo", "ct2")
        mlx = resolve_model_id("large-v3-turbo", "mlx")

        assert ct2 == "deepdml/faster-whisper-large-v3-turbo-ct2"
        assert mlx == "mlx-community/whisper-large-v3-turbo"

    def test_every_alias_defines_both_backends(self):
        for name, targets in MODEL_ALIASES.items():
            assert targets.get("ct2"), f"{name} is missing a ct2 target"
            assert targets.get("mlx"), f"{name} is missing an mlx target"

    def test_explicit_repo_id_passes_through(self):
        repo = "mlx-community/whisper-large-v3-turbo"

        assert resolve_model_id(repo, "ct2") == repo

    def test_unknown_short_name_is_left_alone(self):
        assert resolve_model_id("nonexistent", "ct2") == "nonexistent"


class TestProgressShim:
    """The MLX backend reports progress by standing in for mlx-whisper's tqdm."""

    def test_updates_are_reported_as_a_fraction(self):
        seen = []
        bar = _TqdmShim(seen.append).tqdm(total=4, unit="frames")

        with bar:
            bar.update(1)
            bar.update(3)

        assert seen == [0.25, 1.0]

    def test_fraction_is_capped_at_one(self):
        seen = []
        bar = _TqdmShim(seen.append).tqdm(total=2)
        bar.update(99)

        assert seen == [1.0]

    def test_a_bar_without_a_total_reports_nothing(self):
        seen = []
        bar = _TqdmShim(seen.append).tqdm()
        bar.update(1)

        assert seen == []

    def test_a_failing_callback_does_not_break_transcription(self):
        def explode(_fraction):
            raise RuntimeError("boom")

        _TqdmShim(explode).tqdm(total=1).update(1)

    def test_mlx_whisper_still_exposes_the_hook_point(self):
        # `mlx_whisper.transcribe` is a function that shadows the submodule of the
        # same name, so `import mlx_whisper.transcribe as x` yields the function
        # and the hook silently never installs. The backend uses importlib. This
        # also fails loudly if an mlx-whisper upgrade drops the tqdm call.
        mlx_whisper = pytest.importorskip(
            "mlx_whisper", reason="Apple Silicon only"
        )

        assert callable(mlx_whisper.transcribe)
        assert hasattr(importlib.import_module("mlx_whisper.transcribe"), "tqdm")


class TestBuildInitialPrompt:

    def test_source_terms_become_the_prompt(self):
        prompt = build_initial_prompt({"キャンペーン": "chiến dịch", "議事録": "biên bản"})

        assert "キャンペーン" in prompt
        assert "議事録" in prompt
        # Only the source side is spoken aloud, so the target must stay out.
        assert "chiến dịch" not in prompt

    def test_no_glossary_yields_no_prompt(self):
        assert build_initial_prompt(None) is None
        assert build_initial_prompt({}) is None

    def test_blank_terms_are_skipped(self):
        assert build_initial_prompt({"  ": "x"}) is None

    def test_prompt_is_capped(self):
        # Whisper only conditions on the tail of the prompt, so an unbounded
        # glossary silently pushes out everything useful.
        prompt = build_initial_prompt({f"term{i}": "x" for i in range(500)})

        assert len(prompt) <= 800
