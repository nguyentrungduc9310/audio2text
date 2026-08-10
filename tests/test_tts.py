import json
import os

import pytest

from core import tts


class TestCleaning:

    def test_it_strips_heading_and_emphasis_markers(self):
        assert tts.clean_for_speech("## Nội dung chính") == "Nội dung chính."
        assert "**" not in tts.clean_for_speech("**【Báo cáo Sales】**")

    def test_a_heading_gains_a_full_stop_so_the_voice_pauses(self):
        assert tts.clean_for_speech("### Quyết định").endswith(".")

    def test_it_does_not_double_the_full_stop(self):
        assert tts.clean_for_speech("## Xong.") == "Xong."

    def test_bullets_lose_their_dash(self):
        assert tts.clean_for_speech("- Đại học Hakodate") == "Đại học Hakodate."

    def test_numbered_bullets_lose_their_number(self):
        assert tts.clean_for_speech("1. Chốt lịch") == "Chốt lịch."

    def test_every_line_ends_a_sentence_so_the_voice_pauses(self):
        # The chunker downstream packs short lines together with a space. A
        # bold pseudo-heading with no full stop is then read straight into the
        # bullet beneath it.
        assert tts.clean_for_speech("**【Báo cáo Sales】**") == "Báo cáo Sales."

    def test_arrows_become_words(self):
        spoken = tts.clean_for_speech("Volleyball ↔ Judo, giấy → app")
        assert "↔" not in spoken and "→" not in spoken

    def test_link_syntax_keeps_only_the_label(self):
        assert tts.clean_for_speech("[biên bản](http://x/y)") == "biên bản."

    def test_blank_lines_do_not_become_empty_sentences(self):
        assert tts.clean_for_speech("A\n\n\nB") == "A.\nB."

    def test_horizontal_rules_are_dropped(self):
        assert tts.clean_for_speech("A\n---\nB") == "A.\nB."

    def test_a_real_summary_line_survives_intact(self):
        # The shape every meeting summary actually uses.
        raw = "**【Báo cáo Sales】**\n- Đại học Hakodate: đang tiến hành."
        assert tts.clean_for_speech(raw) == (
            "Báo cáo Sales.\nĐại học Hakodate: đang tiến hành."
        )


class TestGuard:

    def test_vietnamese_is_readable(self):
        assert tts.unreadable_reason("Cuộc họp hôm nay bàn về tiến độ dự án.") is None

    def test_japanese_is_refused(self):
        reason = tts.unreadable_reason("おはようございます。神田さん戻ってくるんで始めましょう。")
        assert reason and "tiếng Việt" in reason

    def test_a_few_japanese_names_inside_vietnamese_are_fine(self):
        text = "Trường THPT 目黒 được cấp ngân sách lớn từ dự án của Tokyo trong năm nay."
        assert tts.unreadable_reason(text) is None

    def test_empty_text_is_refused(self):
        assert tts.unreadable_reason("   ") is not None

    def test_punctuation_only_is_refused(self):
        assert tts.unreadable_reason("--- ... ###") is not None


class TestVoices:

    def test_the_default_is_one_of_the_presets(self):
        assert tts.DEFAULT_VOICE in tts.VOICES

    def test_all_ten_presets_are_listed(self):
        assert len(tts.VOICES) == 10


def _write_cache(folder, text, voice):
    with open(tts.speech_path(str(folder)), "wb") as handle:
        handle.write(b"fake m4a")
    with open(tts.speech_meta_path(str(folder)), "w", encoding="utf-8") as handle:
        json.dump({"sha256": tts.text_digest(text), "voice": voice}, handle)


class TestCache:

    def test_nothing_cached_for_a_fresh_folder(self, tmp_path):
        assert tts.cached_speech(str(tmp_path), "xin chào", tts.DEFAULT_VOICE) is None

    def test_a_matching_cache_is_returned(self, tmp_path):
        _write_cache(tmp_path, "xin chào", tts.DEFAULT_VOICE)
        assert tts.cached_speech(str(tmp_path), "xin chào", tts.DEFAULT_VOICE)

    def test_changed_text_invalidates_it(self, tmp_path):
        _write_cache(tmp_path, "xin chào", tts.DEFAULT_VOICE)
        assert tts.cached_speech(str(tmp_path), "chào nhé", tts.DEFAULT_VOICE) is None

    def test_a_different_voice_invalidates_it(self, tmp_path):
        _write_cache(tmp_path, "xin chào", tts.DEFAULT_VOICE)
        assert tts.cached_speech(str(tmp_path), "xin chào", "Bình An") is None

    def test_a_missing_audio_file_invalidates_it(self, tmp_path):
        _write_cache(tmp_path, "xin chào", tts.DEFAULT_VOICE)
        os.remove(tts.speech_path(str(tmp_path)))
        assert tts.cached_speech(str(tmp_path), "xin chào", tts.DEFAULT_VOICE) is None

    def test_a_corrupt_sidecar_invalidates_it(self, tmp_path):
        _write_cache(tmp_path, "xin chào", tts.DEFAULT_VOICE)
        with open(tts.speech_meta_path(str(tmp_path)), "w") as handle:
            handle.write("{not json")
        assert tts.cached_speech(str(tmp_path), "xin chào", tts.DEFAULT_VOICE) is None


class TestAvailability:

    def test_it_reports_a_missing_venv(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tts, "VENV_PYTHON", str(tmp_path / "nope"))
        assert "setup.sh" in tts.voice_available()

    def test_a_present_venv_is_fine(self, tmp_path, monkeypatch):
        for name in ("VENV_PYTHON", "WORKER"):
            path = tmp_path / name
            path.write_text("")
            monkeypatch.setattr(tts, name, str(path))
        assert tts.voice_available() is None


def _fake_worker(monkeypatch, lines, code=0):
    """Stand in for the 3.12 worker and for ffmpeg, so no model is ever loaded."""
    monkeypatch.setattr(tts, "voice_available", lambda: None)
    monkeypatch.setattr(tts, "_to_m4a",
                        lambda wav, out: open(out, "wb").write(b"m4a"))

    class FakeProcess:
        def __init__(self):
            self.stdout = iter(line + "\n" for line in lines)
            self.returncode = code

        def wait(self):
            return code

        def poll(self):
            return code

        def kill(self):
            pass

    def fake_popen(argv, **kwargs):
        # The worker writes the WAV; nothing else does.
        if code == 0:
            index = argv.index("--out")
            open(argv[index + 1], "wb").write(b"RIFF")
        return FakeProcess()

    monkeypatch.setattr(tts.subprocess, "Popen", fake_popen)


class TestSynthesis:

    def test_progress_is_reported_per_chunk(self, tmp_path, monkeypatch):
        seen = []
        _fake_worker(monkeypatch, [
            '{"chunk": 0, "of": 2, "stage": "loading"}',
            '{"chunk": 1, "of": 2}',
            '{"chunk": 2, "of": 2}',
            '{"done": true}',
        ])

        tts.synthesize(str(tmp_path), "Xin chào.", tts.DEFAULT_VOICE,
                       on_progress=lambda done, total: seen.append((done, total)))

        # The loading line counts: it is what puts a total on screen during the
        # eight seconds the model takes to appear.
        assert seen == [(0, 2), (1, 2), (2, 2)]

    def test_it_writes_the_audio_and_a_sidecar(self, tmp_path, monkeypatch):
        _fake_worker(monkeypatch, ['{"done": true}'])

        out = tts.synthesize(str(tmp_path), "Xin chào.", "Bình An")

        assert out == tts.speech_path(str(tmp_path))
        assert tts.cached_speech(str(tmp_path), "Xin chào.", "Bình An") == out

    def test_noise_on_stdout_is_ignored(self, tmp_path, monkeypatch):
        # The HF hub prints an unauthenticated-request warning on every run.
        _fake_worker(monkeypatch, [
            "Warning: You are sending unauthenticated requests to the HF Hub.",
            '{"done": true}',
        ])

        assert tts.synthesize(str(tmp_path), "Xin chào.", tts.DEFAULT_VOICE)

    def test_a_worker_error_is_raised_with_its_message(self, tmp_path, monkeypatch):
        _fake_worker(monkeypatch, ['{"error": "model hỏng"}'], code=1)

        with pytest.raises(tts.TTSError, match="model hỏng"):
            tts.synthesize(str(tmp_path), "Xin chào.", tts.DEFAULT_VOICE)

    def test_a_crash_with_no_message_still_raises(self, tmp_path, monkeypatch):
        _fake_worker(monkeypatch, [], code=1)

        with pytest.raises(tts.TTSError):
            tts.synthesize(str(tmp_path), "Xin chào.", tts.DEFAULT_VOICE)

    def test_it_refuses_text_it_cannot_read(self, tmp_path, monkeypatch):
        _fake_worker(monkeypatch, ['{"done": true}'])

        with pytest.raises(tts.TTSError, match="tiếng Việt"):
            tts.synthesize(str(tmp_path), "おはようございます。神田さん。",
                           tts.DEFAULT_VOICE)

    def test_a_missing_voice_is_refused_before_anything_runs(self, tmp_path,
                                                             monkeypatch):
        monkeypatch.setattr(tts, "voice_available", lambda: "chưa cài giọng đọc")

        with pytest.raises(tts.TTSError, match="chưa cài"):
            tts.synthesize(str(tmp_path), "Xin chào.", tts.DEFAULT_VOICE)
