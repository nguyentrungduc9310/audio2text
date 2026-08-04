import os

from core.meeting_pipeline import (
    cleanup_tracks,
    display_name,
    process_meeting,
    read_meta,
    rename_meeting,
    slugify,
    srt_segments,
)


class FakeTranscriber:
    """Returns canned segments per file, so the pipeline can be tested alone."""

    def __init__(self, by_path=None, fail_on=None):
        self.by_path = by_path or {}
        self.fail_on = fail_on or set()
        self.calls = []

    def transcribe(self, path, **kwargs):
        self.calls.append(path)
        name = os.path.basename(path)
        if name in self.fail_on:
            raise RuntimeError("ASR exploded")
        segments = self.by_path.get(name, [])
        return "", segments, "vi"


class FakeProvider:
    """Answers the pipeline's three call sites distinctly.

    The pipeline summarises, then translates, then names the meeting, all through
    the same `generate`. Telling them apart by system prompt lets a test assert
    which step produced which file.
    """

    def __init__(self, available=True, raises=None, fail_step=None):
        self._available = available
        self.raises = raises
        self.fail_step = fail_step
        self.prompts = []
        self.steps = []

    def is_available(self):
        return self._available

    def context_window(self):
        return 180000

    def prompt_for(self, step):
        """The prompt sent for a given step. Order shifts as steps are added."""
        for sent, kind in zip(self.prompts, self.steps):
            if kind == step:
                return sent
        raise AssertionError(f"no {step} call was made; saw {self.steps}")

    @staticmethod
    def _step(system_prompt):
        # Match on "summarizer" rather than "translate": the summariser's own
        # prompt contains the words "Do NOT translate".
        if "phân loại" in system_prompt:
            return "classify"
        if "tiêu đề" in system_prompt:
            return "title"
        if "summarizer" in system_prompt.lower():
            return "summarize"
        return "translate"

    def generate(self, prompt, system_prompt="", model=None, temperature=0.3, on_token=None):
        step = self._step(system_prompt)
        self.prompts.append(prompt)
        self.steps.append(step)
        if self.raises:
            raise RuntimeError(self.raises)
        if self.fail_step == step:
            raise RuntimeError(f"{step} exploded")
        from core.llm_provider import LLMResponse
        text = dict({
            "summarize": "TÓM TẮT",
            "translate": "BẢN DỊCH",
            "title": "Họp tiến độ dự án",
            "classify": "general",
        }, **getattr(self, "answers", {}))[step]
        return LLMResponse(text=text, model="sonnet", provider="claude-cli")


def make_tracks(tmp_path):
    them = tmp_path / "them.wav"
    me = tmp_path / "me.wav"
    them.write_bytes(b"x")
    me.write_bytes(b"x")
    return str(them), str(me)


class TestOutputs:

    def test_the_transcript_carries_speaker_labels(self, tmp_path):
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber({
            "them.wav": [{"start": 1.0, "end": 2.0, "text": "Bạn xong chưa?"}],
            "me.wav": [{"start": 3.0, "end": 4.0, "text": "Rồi ạ"}],
        })

        report = process_meeting(str(tmp_path), them, me, transcriber, FakeProvider())

        text = open(report["transcript_path"], encoding="utf-8").read()
        assert "[Họ] Bạn xong chưa?" in text
        assert "[Tôi] Rồi ạ" in text

    def test_both_tracks_are_transcribed(self, tmp_path):
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber()

        process_meeting(str(tmp_path), them, me, transcriber, FakeProvider())

        assert len(transcriber.calls) == 2

    def test_the_srt_cue_names_the_speaker(self, tmp_path):
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber({
            "them.wav": [{"start": 0.0, "end": 1.0, "text": "xin chào"}],
        })

        report = process_meeting(str(tmp_path), them, me, transcriber, FakeProvider())

        srt = open(report["srt_path"], encoding="utf-8").read()
        assert "[Họ] xin chào" in srt
        assert "00:00:00,000 --> 00:00:01,000" in srt

    def test_a_followup_note_is_left_for_claude(self, tmp_path):
        them, me = make_tracks(tmp_path)

        process_meeting(str(tmp_path), them, me, FakeTranscriber(), FakeProvider())

        note = open(os.path.join(str(tmp_path), "CLAUDE.md"), encoding="utf-8").read()
        assert "transcript.txt" in note

    def test_the_summary_is_written(self, tmp_path):
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber({"them.wav": [{"start": 0, "end": 1, "text": "nội dung"}]})

        report = process_meeting(str(tmp_path), them, me, transcriber, FakeProvider())

        assert open(report["summary_path"], encoding="utf-8").read() == "TÓM TẮT"

    def test_the_summariser_is_told_what_the_labels_mean(self, tmp_path):
        them, me = make_tracks(tmp_path)
        provider = FakeProvider()
        transcriber = FakeTranscriber({"them.wav": [{"start": 0, "end": 1, "text": "x"}]})

        process_meeting(str(tmp_path), them, me, transcriber, provider)

        summarising = provider.prompt_for("summarize")
        assert "[Tôi]" in summarising
        assert "[Họ]" in summarising


class TestMeetingKind:
    """The kind decides the summary's shape, so it has to survive the run."""

    def _meeting(self, tmp_path):
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber({
            "them.wav": [{"start": 0, "end": 1, "text": "Màn hình lưu bị lỗi"}],
        })
        return them, me, transcriber

    def test_the_detected_kind_is_reported(self, tmp_path):
        them, me, transcriber = self._meeting(tmp_path)
        provider = FakeProvider()
        provider.answers = {"classify": "feedback"}

        report = process_meeting(str(tmp_path), them, me, transcriber, provider)

        assert report["kind"] == "feedback"

    def test_the_format_reaches_the_summariser(self, tmp_path):
        them, me, transcriber = self._meeting(tmp_path)
        provider = FakeProvider()
        provider.answers = {"classify": "feedback"}

        process_meeting(str(tmp_path), them, me, transcriber, provider)

        assert "Cách tái hiện" in provider.prompt_for("summarize")

    def test_an_explicit_kind_skips_detection(self, tmp_path):
        # The escape hatch for when the model decides wrong.
        them, me, transcriber = self._meeting(tmp_path)
        provider = FakeProvider()

        report = process_meeting(str(tmp_path), them, me, transcriber, provider,
                                 meeting_kind="spec")

        assert report["kind"] == "spec"
        assert "classify" not in provider.steps
        assert "Quyết định đã chốt" in provider.prompt_for("summarize")

    def test_the_kind_is_written_where_the_ui_can_read_it(self, tmp_path):
        # Nothing else in the folder records it, and the list is drawn long
        # after this process has gone.
        them, me, transcriber = self._meeting(tmp_path)
        provider = FakeProvider()
        provider.answers = {"classify": "feedback"}

        report = process_meeting(str(tmp_path), them, me, transcriber, provider)

        assert read_meta(report["directory"])["kind"] == "feedback"

    def test_a_folder_without_meta_reads_as_empty(self, tmp_path):
        assert read_meta(str(tmp_path)) == {}

    def test_unreadable_meta_does_not_crash_the_listing(self, tmp_path):
        (tmp_path / "meta.json").write_text("{not json", encoding="utf-8")

        assert read_meta(str(tmp_path)) == {}


class TestFailureHandling:

    def test_a_failed_summary_still_leaves_the_transcript(self, tmp_path):
        # The transcript is the artefact worth protecting — it cannot be
        # regenerated once the meeting is over, but a summary can.
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber({"them.wav": [{"start": 0, "end": 1, "text": "nội dung"}]})

        report = process_meeting(
            str(tmp_path), them, me, transcriber, FakeProvider(raises="rate limited")
        )

        assert os.path.exists(report["transcript_path"])
        assert report["summary_path"] is None
        assert "rate limited" in report["summary_error"]

    def test_no_provider_is_reported_not_silently_skipped(self, tmp_path):
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber({"them.wav": [{"start": 0, "end": 1, "text": "x"}]})

        report = process_meeting(
            str(tmp_path), them, me, transcriber, FakeProvider(available=False)
        )

        assert report["summary_error"] == "no LLM provider available"
        assert os.path.exists(report["transcript_path"])

    def test_one_dead_track_does_not_lose_the_other(self, tmp_path):
        # The microphone can fail to open while the tap keeps working.
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber(
            by_path={"them.wav": [{"start": 0, "end": 1, "text": "vẫn nghe được"}]},
            fail_on={"me.wav"},
        )

        report = process_meeting(str(tmp_path), them, me, transcriber, FakeProvider())

        assert report["segments"] == 1
        assert "vẫn nghe được" in open(report["transcript_path"], encoding="utf-8").read()

    def test_a_missing_track_file_is_tolerated(self, tmp_path):
        them, _ = make_tracks(tmp_path)
        transcriber = FakeTranscriber({"them.wav": [{"start": 0, "end": 1, "text": "x"}]})

        report = process_meeting(
            str(tmp_path), them, str(tmp_path / "absent.wav"), transcriber, FakeProvider()
        )

        assert report["segments"] == 1

    def test_silence_is_reported_and_not_summarised(self, tmp_path):
        them, me = make_tracks(tmp_path)
        provider = FakeProvider()

        report = process_meeting(str(tmp_path), them, me, FakeTranscriber(), provider)

        assert report["has_speech"] is False
        assert provider.prompts == []
        assert report["summary_path"] is None


class TestTranslation:
    """Meetings are held in Japanese; the summary has to be readable in Vietnamese."""

    def _japanese_meeting(self, tmp_path):
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber({
            "them.wav": [{"start": 0, "end": 2, "text": "進捗を報告します"}],
        })
        transcriber.transcribe = lambda path, **kw: (
            "", transcriber.by_path.get(os.path.basename(path), []), "ja"
        )
        return them, me, transcriber

    def test_the_summary_file_holds_the_translation(self, tmp_path):
        them, me, transcriber = self._japanese_meeting(tmp_path)

        report = process_meeting(
            str(tmp_path), them, me, transcriber, FakeProvider(), target_lang="vi"
        )

        assert open(report["summary_path"], encoding="utf-8").read() == "BẢN DỊCH"

    def test_the_original_summary_is_kept_alongside(self, tmp_path):
        # Needed to check a translation against what was actually said.
        them, me, transcriber = self._japanese_meeting(tmp_path)

        report = process_meeting(
            str(tmp_path), them, me, transcriber, FakeProvider(), target_lang="vi"
        )

        assert open(report["original_summary_path"], encoding="utf-8").read() == "TÓM TẮT"

    def test_the_summary_is_made_before_the_translation(self, tmp_path):
        # Summarising across a language boundary in one step loses detail.
        them, me, transcriber = self._japanese_meeting(tmp_path)
        provider = FakeProvider()

        process_meeting(str(tmp_path), them, me, transcriber, provider, target_lang="vi")

        assert provider.steps.index("summarize") < provider.steps.index("translate")

    def test_a_meeting_already_in_the_target_language_is_not_translated(self, tmp_path):
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber({"them.wav": [{"start": 0, "end": 1, "text": "chào"}]})
        provider = FakeProvider()

        report = process_meeting(
            str(tmp_path), them, me, transcriber, provider, target_lang="vi"
        )

        assert "translate" not in provider.steps
        assert report["original_summary_path"] is None

    def test_a_failed_translation_leaves_the_original_summary_readable(self, tmp_path):
        # Losing the translation must not also lose the summary.
        them, me, transcriber = self._japanese_meeting(tmp_path)

        report = process_meeting(
            str(tmp_path), them, me, transcriber,
            FakeProvider(fail_step="translate"), target_lang="vi",
        )

        assert open(report["summary_path"], encoding="utf-8").read() == "TÓM TẮT"
        assert "translate exploded" in report["translate_error"]

    def test_translation_is_skipped_when_no_target_is_set(self, tmp_path):
        them, me, transcriber = self._japanese_meeting(tmp_path)
        provider = FakeProvider()

        process_meeting(str(tmp_path), them, me, transcriber, provider, target_lang=None)

        assert "translate" not in provider.steps


class TestTrackCleanup:
    """The raw captures run 777 MB per hour against 34 MB for the mixdown."""

    def test_the_raw_tracks_are_removed_once_they_are_redundant(self, tmp_path):
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber({"them.wav": [{"start": 0, "end": 1, "text": "x"}]})

        class Mixer:
            def mix(self, them_path, me_path, output, me_offset=0.0):
                open(output, "wb").write(b"mixed")
                return output

        report = process_meeting(
            str(tmp_path), them, me, transcriber, FakeProvider(), recorder=Mixer()
        )

        assert not os.path.exists(them)
        assert not os.path.exists(me)
        assert report["freed_bytes"] > 0

    def test_the_tracks_survive_when_no_mixdown_was_made(self, tmp_path):
        # Deleting them here would leave no audio at all.
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber({"them.wav": [{"start": 0, "end": 1, "text": "x"}]})

        report = process_meeting(
            str(tmp_path), them, me, transcriber, FakeProvider(), recorder=None
        )

        # The folder is renamed once it has a title, so look inside the result.
        assert os.path.exists(os.path.join(report["directory"], "them.wav"))

    def test_the_tracks_survive_when_nothing_was_recognised(self, tmp_path):
        # Silence may mean the ASR failed, and a retry needs the audio.
        them, me = make_tracks(tmp_path)

        report = process_meeting(str(tmp_path), them, me, FakeTranscriber(), FakeProvider())

        assert os.path.exists(os.path.join(report["directory"], "them.wav"))
        assert os.path.exists(os.path.join(report["directory"], "me.wav"))

    def test_cleanup_can_be_switched_off(self, tmp_path, monkeypatch):
        monkeypatch.setenv("A2T_KEEP_RAW_TRACKS", "1")
        track = tmp_path / "them.wav"
        track.write_bytes(b"x" * 100)

        assert cleanup_tracks([str(track)]) == 0
        assert track.exists()

    def test_a_missing_file_is_not_an_error(self, tmp_path):
        assert cleanup_tracks([str(tmp_path / "gone.wav"), None]) == 0


class TestMeetingNaming:

    def test_a_title_is_slugged_into_the_folder_name(self, tmp_path):
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber({"them.wav": [{"start": 0, "end": 1, "text": "x"}]})

        report = process_meeting(str(tmp_path), them, me, transcriber, FakeProvider())

        assert report["directory"].endswith("-hop-tien-do-du-an")
        assert report["title"] == "Họp tiến độ dự án"

    def test_the_reported_paths_follow_the_rename(self, tmp_path):
        # A stale path here means the UI shows "not found" for every meeting.
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber({"them.wav": [{"start": 0, "end": 1, "text": "x"}]})

        report = process_meeting(str(tmp_path), them, me, transcriber, FakeProvider())

        assert os.path.exists(report["transcript_path"])
        assert os.path.exists(report["summary_path"])

    def test_a_failed_title_call_leaves_the_meeting_intact(self, tmp_path):
        them, me = make_tracks(tmp_path)
        transcriber = FakeTranscriber({"them.wav": [{"start": 0, "end": 1, "text": "x"}]})

        report = process_meeting(
            str(tmp_path), them, me, transcriber, FakeProvider(fail_step="title")
        )

        assert report["title"] is None
        assert os.path.exists(report["summary_path"])


class TestSlugify:

    def test_vietnamese_tone_marks_are_stripped(self):
        # The folder name gets typed into a terminal to continue with Claude.
        assert slugify("Họp tiến độ dự án") == "hop-tien-do-du-an"

    def test_the_crossed_d_becomes_d(self):
        assert slugify("Đánh giá") == "danh-gia"

    def test_path_separators_cannot_survive(self):
        assert "/" not in slugify("a/b/../c")

    def test_punctuation_and_quotes_are_dropped(self):
        assert slugify('Họp "khẩn" — Q3!') == "hop-khan-q3"

    def test_long_titles_are_truncated(self):
        assert len(slugify("mot " * 60)) <= 60

    def test_an_empty_title_yields_an_empty_slug(self):
        assert slugify("") == ""

    def test_a_title_with_nothing_usable_yields_an_empty_slug(self):
        assert slugify("日本語のみ") == ""


class TestDisplayName:
    """Folder names are built to be typed at a shell. A picker needs to read."""

    def test_the_timestamp_becomes_a_time(self):
        assert display_name("2026-08-03-0909") == "03/08 09:09"

    def test_the_slug_becomes_words_again(self):
        label = display_name("2026-08-03-0909-chinh-sua-giao-dien")

        assert label == "03/08 09:09 · chinh sua giao dien"

    def test_a_long_name_is_cut_at_a_word(self):
        label = display_name("2026-08-03-0909-" + "-".join(["chinhsua"] * 12), width=20)

        assert label.endswith("…")
        assert "chinhsua chinhsua" in label
        assert len(label) < 40

    def test_something_that_is_not_a_meeting_folder_is_left_alone(self):
        # Better an odd label than a crash in the middle of the picker.
        assert display_name("ghi-chu-linh-tinh") == "ghi-chu-linh-tinh"
        assert display_name("") == ""
        assert display_name(None) == ""

    def test_a_real_folder_name_round_trips(self):
        folder = "2026-08-03-0909-chinh-sua-giao-dien-man-hinh-nhap-lieu-va-dinh-kem-file"

        label = display_name(folder)

        assert label.startswith("03/08 09:09 · ")
        assert "-" not in label.split("· ", 1)[1]


class TestRename:

    def test_the_slug_is_appended_to_the_timestamp(self, tmp_path):
        directory = tmp_path / "2026-07-30-1400"
        directory.mkdir()

        renamed = rename_meeting(str(directory), "hop-tien-do")

        assert renamed.endswith("2026-07-30-1400-hop-tien-do")

    def test_an_empty_slug_leaves_the_folder_alone(self, tmp_path):
        directory = tmp_path / "2026-07-30-1400"
        directory.mkdir()

        assert rename_meeting(str(directory), "") == str(directory)

    def test_a_name_collision_leaves_the_folder_alone(self, tmp_path):
        directory = tmp_path / "2026-07-30-1400"
        directory.mkdir()
        (tmp_path / "2026-07-30-1400-hop").mkdir()

        assert rename_meeting(str(directory), "hop") == str(directory)


class TestSrtSegments:

    def test_the_label_is_prefixed_once(self):
        out = srt_segments([{"start": 0, "end": 1, "text": "chào", "speaker": "Tôi"}])

        assert out[0]["text"] == "[Tôi] chào"

    def test_timings_are_left_alone(self):
        out = srt_segments([{"start": 5.5, "end": 6.5, "text": "x", "speaker": "Họ"}])

        assert out[0]["start"] == 5.5
        assert out[0]["end"] == 6.5
