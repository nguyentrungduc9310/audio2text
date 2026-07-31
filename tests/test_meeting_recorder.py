import os
from datetime import datetime

import pytest

from core.meeting_recorder import (
    CallDetector,
    MeetingRecorder,
    alignment_offset,
    content_overlap,
    drop_degenerate_segments,
    drop_echo_segments,
    format_labelled_transcript,
    is_degenerate,
    meeting_dir_name,
    merge_speaker_segments,
    parse_event,
    resolve_input_index,
    shift_segments,
    tracks_are_duplicates,
    unique_dir,
)


FFMPEG_LISTING = """[AVFoundation indev @ 0x1] AVFoundation video devices:
[AVFoundation indev @ 0x1] [0] FaceTime HD Camera
[AVFoundation indev @ 0x1] AVFoundation audio devices:
[AVFoundation indev @ 0x1] [0] Microsoft Teams Audio
[AVFoundation indev @ 0x1] [1] MacBook Pro Microphone
[AVFoundation indev @ 0x1] [2] DUC's iPhone Microphone
"""


class TestInputResolution:

    def test_the_named_device_wins_over_its_position(self):
        # Plugging in a phone shifts every index, so the name is the identifier.
        assert resolve_input_index(FFMPEG_LISTING, "MacBook Pro Microphone") == "1"

    def test_a_device_further_down_the_list_is_found(self):
        assert resolve_input_index(FFMPEG_LISTING, "DUC's iPhone Microphone") == "2"

    def test_a_video_device_name_never_returns_a_video_index(self):
        # ffmpeg numbers video and audio separately, both from zero, so matching
        # across sections would silently record from the wrong device.
        listing = FFMPEG_LISTING.replace("[0] FaceTime HD Camera", "[7] FaceTime HD Camera")

        assert resolve_input_index(listing, "FaceTime HD Camera") != "7"

    def test_a_listing_with_no_audio_inputs_resolves_to_nothing(self):
        listing = (
            "[AVFoundation indev @ 0x1] AVFoundation video devices:\n"
            "[AVFoundation indev @ 0x1] [0] FaceTime HD Camera\n"
            "[AVFoundation indev @ 0x1] AVFoundation audio devices:\n"
        )

        assert resolve_input_index(listing, "MacBook Pro Microphone") is None

    def test_an_unknown_name_falls_back_to_the_first_audio_input(self):
        # Better to record from something than to drop the user's own voice.
        assert resolve_input_index(FFMPEG_LISTING, "Unplugged Headset") == "0"

    def test_an_empty_name_resolves_to_nothing(self):
        assert resolve_input_index(FFMPEG_LISTING, "") is None

    def test_an_empty_listing_resolves_to_nothing(self):
        assert resolve_input_index("", "MacBook Pro Microphone") is None


class TestCallDetection:

    def test_a_call_must_persist_before_recording_starts(self):
        # A notification chime holding the mic for a moment is not a meeting.
        detector = CallDetector(start_after=20, stop_after=45)

        assert detector.update(True, 0) is None
        assert detector.update(True, 10) is None
        assert detector.update(True, 19) is None
        assert detector.update(True, 20) == "start"

    def test_a_brief_call_never_triggers(self):
        detector = CallDetector(start_after=20, stop_after=45)

        detector.update(True, 0)
        detector.update(True, 5)
        assert detector.update(False, 6) is None
        assert detector.recording is False

    def test_recording_survives_a_short_mute(self):
        # Muting yourself, or macOS switching audio devices mid-call, must not
        # end the meeting.
        detector = CallDetector(start_after=20, stop_after=45)
        detector.update(True, 0)
        detector.update(True, 20)

        assert detector.update(False, 30) is None
        assert detector.update(True, 40) is None
        assert detector.recording is True

    def test_a_sustained_silence_stops_the_recording(self):
        detector = CallDetector(start_after=20, stop_after=45)
        detector.update(True, 0)
        detector.update(True, 20)

        assert detector.update(False, 30) is None
        assert detector.update(False, 74) is None
        assert detector.update(False, 75) == "stop"

    def test_the_idle_clock_restarts_after_a_reconnect(self):
        detector = CallDetector(start_after=20, stop_after=45)
        detector.update(True, 0)
        detector.update(True, 20)
        detector.update(False, 30)
        detector.update(True, 40)

        assert detector.update(False, 50) is None
        assert detector.update(False, 94) is None
        assert detector.update(False, 95) == "stop"

    def test_start_is_reported_once_not_on_every_sample(self):
        detector = CallDetector(start_after=10, stop_after=45)
        detector.update(True, 0)

        assert detector.update(True, 10) == "start"
        assert detector.update(True, 20) is None
        assert detector.update(True, 30) is None


class TestAlignment:

    def test_a_late_microphone_is_pushed_forward(self):
        # ffmpeg spends about a second opening the device while the tap is
        # already running. Both stop together, so the mic file comes out shorter
        # by exactly that lag.
        assert alignment_offset(them_seconds=100.0, me_seconds=98.5) == pytest.approx(1.5)

    def test_an_early_microphone_is_pulled_back(self):
        assert alignment_offset(them_seconds=98.0, me_seconds=100.0) == pytest.approx(-2.0)

    def test_equal_lengths_need_no_shift(self):
        assert alignment_offset(100.0, 100.0) == 0.0

    def test_an_implausible_difference_means_unknown_not_a_late_start(self):
        # On a real 33-minute meeting ffmpeg stopped early. The files differed by
        # 230s, which was read as a very late start and shifted every microphone
        # segment four minutes into the meeting — putting the opening remarks
        # after the discussion and stopping the echo filter matching anything.
        assert alignment_offset(them_seconds=1973.0, me_seconds=1743.0) == 0.0

    def test_the_cap_applies_in_both_directions(self):
        assert alignment_offset(them_seconds=100.0, me_seconds=900.0) == 0.0

    def test_a_lag_within_reason_is_still_applied(self):
        # ffmpeg genuinely needs about three seconds to open the device.
        assert alignment_offset(them_seconds=1000.0, me_seconds=997.0) == pytest.approx(3.0)

    def test_a_missing_track_yields_no_shift(self):
        assert alignment_offset(None, 100.0) == 0.0
        assert alignment_offset(100.0, None) == 0.0

    def test_shifting_moves_both_ends(self):
        shifted = shift_segments([{"start": 10.0, "end": 12.0, "text": "x"}], 1.5)

        assert shifted[0]["start"] == pytest.approx(11.5)
        assert shifted[0]["end"] == pytest.approx(13.5)

    def test_shifting_never_produces_a_negative_timestamp(self):
        # A negative start would break SRT output downstream.
        shifted = shift_segments([{"start": 0.5, "end": 1.0, "text": "x"}], -2.0)

        assert shifted[0]["start"] == 0.0
        assert shifted[0]["end"] >= shifted[0]["start"]

    def test_a_zero_shift_leaves_segments_untouched(self):
        original = [{"start": 1.0, "end": 2.0, "text": "x"}]

        assert shift_segments(original, 0) == original

    def test_other_fields_survive_the_shift(self):
        shifted = shift_segments([{"start": 1.0, "end": 2.0, "text": "hello"}], 1.0)

        assert shifted[0]["text"] == "hello"

    def test_alignment_puts_the_replies_in_the_right_order(self):
        # The failure this guards: the mic lagged the tap by two seconds, so the
        # user's answer sorted ahead of the question it answered.
        them = [{"start": 10.0, "end": 12.0, "text": "Bạn xong chưa?"}]
        me_raw = [{"start": 10.5, "end": 11.5, "text": "Rồi ạ"}]

        offset = alignment_offset(them_seconds=100.0, me_seconds=98.0)
        merged = merge_speaker_segments(shift_segments(me_raw, offset), them)

        assert [s["text"] for s in merged] == ["Bạn xong chưa?", "Rồi ạ"]


class TestEchoRemoval:
    """Speaker bleed, measured on a real recording.

    Playing four Vietnamese sentences through the laptop speakers produced every
    one of them twice: once from the tap, once from the microphone hearing the
    speakers. The far side ended up labelled as the user as well as themselves.
    Similarity between the two recognitions ran 0.78-0.96; genuine exchanges in
    the same recording ran 0.26-0.33.
    """

    def test_the_microphone_echo_of_a_reply_is_dropped(self):
        theirs = [{"start": 1.0, "end": 5.0,
                   "text": "Chào mọi người, hôm nay chúng ta họp về tiến độ dự án "
                           "chuyển gọi nói thành văn bản"}]
        mine = [{"start": 1.2, "end": 5.2,
                 "text": "Chào mọi người, hôm nay chúng ta họp về tiến bộ dự án "
                         "chuyển tọc nói thành văn bản."}]

        assert drop_echo_segments(mine, theirs) == []

    def test_a_noisier_echo_is_still_caught(self):
        # This pair scored 0.778 — the weakest real echo observed.
        theirs = [{"start": 10.0, "end": 14.0,
                   "text": "Mô lực nhận dạng đã chạy xong, tốc độ đanh gấp 21 lần "
                           "thời gian thực"}]
        mine = [{"start": 10.3, "end": 14.3,
                 "text": "Mô đường nhận dạng đã chạy xong, tất cả danh gấp 2 đôi nốt "
                         "đồng thời gian thực."}]

        assert drop_echo_segments(mine, theirs) == []

    def test_a_genuine_reply_survives(self):
        # The user answering must never be mistaken for speaker bleed.
        theirs = [{"start": 1.0, "end": 3.0, "text": "Bạn đã xong phần báo cáo chưa?"}]
        mine = [{"start": 3.5, "end": 5.0, "text": "Rồi ạ, em gửi anh chiều nay."}]

        assert len(drop_echo_segments(mine, theirs)) == 1

    def test_matching_words_at_a_different_time_are_kept(self):
        # Someone repeating a phrase minutes later is not an echo.
        theirs = [{"start": 1.0, "end": 3.0, "text": "hoãn release sang tuần sau"}]
        mine = [{"start": 600.0, "end": 602.0, "text": "hoãn release sang tuần sau"}]

        assert len(drop_echo_segments(mine, theirs)) == 1

    def test_only_the_overlapping_segments_are_removed(self):
        theirs = [{"start": 1.0, "end": 3.0, "text": "xin chào tất cả mọi người"}]
        mine = [
            {"start": 1.1, "end": 3.1, "text": "xin chào tất cả mọi người"},
            {"start": 8.0, "end": 9.0, "text": "tôi có một câu hỏi khác"},
        ]

        kept = drop_echo_segments(mine, theirs)

        assert [s["text"] for s in kept] == ["tôi có một câu hỏi khác"]

    def test_nothing_is_dropped_when_the_far_side_is_empty(self):
        mine = [{"start": 1.0, "end": 2.0, "text": "chỉ mình tôi nói"}]

        assert drop_echo_segments(mine, []) == mine

    def test_an_empty_microphone_track_stays_empty(self):
        assert drop_echo_segments([], [{"start": 0, "end": 1, "text": "x"}]) == []

    def test_blank_microphone_segments_are_discarded(self):
        kept = drop_echo_segments(
            [{"start": 1.0, "end": 2.0, "text": "   "}],
            [{"start": 5.0, "end": 6.0, "text": "khác hẳn"}],
        )

        assert kept == []


class TestDegenerateSegments:
    """Whisper fills trailing silence with a run of one repeated character.

    A real recording ended with a line of roughly 200 "・" characters, which
    reached the transcript and would have been paid for again at summary time.
    """

    def test_a_long_run_of_one_character_is_dropped(self):
        assert is_degenerate("・" * 200) is True

    def test_a_run_of_dots_is_dropped(self):
        assert is_degenerate("..................") is True

    def test_real_speech_is_kept(self):
        assert is_degenerate("Vì vậy tôi đề nghị hoãn phát hành sang tuần sau") is False

    def test_a_short_reply_is_kept(self):
        # "Rồi ạ" has few distinct characters but is far too short to be noise.
        assert is_degenerate("Rồi ạ") is False

    def test_a_short_run_is_left_alone(self):
        assert is_degenerate("...") is False

    def test_a_repeated_word_is_kept(self):
        # Emphasis is speech, and it has plenty of distinct characters.
        assert is_degenerate("không không không không") is False

    def test_filtering_keeps_the_speech_and_removes_the_noise(self):
        segments = [
            {"start": 0.0, "end": 2.0, "text": "Chào mọi người"},
            {"start": 2.0, "end": 30.0, "text": "・" * 150},
        ]

        kept = drop_degenerate_segments(segments)

        assert [s["text"] for s in kept] == ["Chào mọi người"]

    def test_an_empty_list_is_handled(self):
        assert drop_degenerate_segments([]) == []


class TestDuplicateTracks:
    """Measured on a real 33-minute Teams call recorded without headphones.

    The microphone heard the whole meeting off the speakers, so both tracks
    carried the same conversation: 73% of the microphone's 4-grams also appeared
    on the tap. The transcript came out at 248 [Họ] lines and exactly 248 [Tôi]
    lines — every sentence twice, half of them attributed to the wrong person.

    Nothing time-based caught it: the two timelines had drifted apart, so
    segment-level matching found 4% of it. Comparing content and ignoring time
    is what works.
    """

    def _talk(self, texts, offset=0.0):
        return [
            {"start": offset + i * 5, "end": offset + i * 5 + 4, "text": t}
            for i, t in enumerate(texts)
        ]

    def test_a_microphone_that_re_recorded_the_speakers_is_detected(self):
        lines = [
            "コンディションの保存のやつは非常にいい感じです",
            "今もう確認済みですかまだ確認中ですか",
            "チケットのステータス更新しておきます",
            "コンディショングラフの表示の仕方について相談です",
            "1週間1ヶ月3ヶ月6ヶ月ってタブがあるんですが",
            "これを指定した期間分この範囲に収めたくて",
            "横のスクロールをなくしたいって場合",
            "同じ幅の中で1週間分も1年分も見えるようにしたい",
        ]
        # Same conversation, recognised slightly differently and out of step.
        mic = self._talk([t.replace("です", "でず").replace("ます", "まず") for t in lines], offset=37)

        assert tracks_are_duplicates(mic, self._talk(lines)) is True

    def test_headphones_leave_the_two_tracks_distinct(self):
        theirs = self._talk([
            "コンディションの保存はいい感じです",
            "確認済みですか",
            "チケットのステータスを更新します",
            "グラフの表示について相談があります",
            "タブが1週間から1年まであります",
            "指定した期間に収めたいです",
            "横スクロールをなくしたい",
            "同じ幅で見えるようにしたい",
        ])
        mine = self._talk([
            "はい承知しました対応します",
            "こちらで調整してみますね",
            "来週までに直しておきます",
            "その方向で進めましょう",
            "私のほうで確認しておきます",
            "ありがとうございました",
            "少し時間をください",
            "資料を共有します",
        ])

        assert tracks_are_duplicates(mine, theirs) is False

    def test_a_short_recording_is_never_judged(self):
        # Two greetings that happen to match say nothing about the setup.
        same = self._talk(["おはようございます", "よろしくお願いします"])

        assert tracks_are_duplicates(same, same) is False

    def test_an_empty_track_is_not_a_duplicate(self):
        assert tracks_are_duplicates([], self._talk(["a"] * 10)) is False

    def test_overlap_is_reported_as_a_fraction(self):
        lines = ["コンディションの保存のやつは非常にいい感じです"] * 10

        assert content_overlap(self._talk(lines), self._talk(lines)) == pytest.approx(1.0)

    def test_overlap_of_unrelated_talk_is_low(self):
        a = self._talk(["まったく別の話をしています"] * 10)
        b = self._talk(["グラフの表示について相談です"] * 10)

        assert content_overlap(a, b) < 0.3


class TestSpeakerMerge:

    def test_two_tracks_interleave_by_time(self):
        mine = [{"start": 1.0, "end": 2.0, "text": "Chào mọi người"}]
        theirs = [{"start": 3.0, "end": 4.0, "text": "Chào bạn"}]

        merged = merge_speaker_segments(mine, theirs)

        assert [s["speaker"] for s in merged] == ["Tôi", "Họ"]
        assert [s["text"] for s in merged] == ["Chào mọi người", "Chào bạn"]

    def test_ordering_follows_the_clock_not_the_track(self):
        mine = [{"start": 5.0, "end": 6.0, "text": "sau"}]
        theirs = [{"start": 1.0, "end": 2.0, "text": "trước"}]

        merged = merge_speaker_segments(mine, theirs)

        assert [s["text"] for s in merged] == ["trước", "sau"]

    def test_a_missing_track_still_produces_a_transcript(self):
        # The mic can fail to open while the tap keeps working.
        merged = merge_speaker_segments([], [{"start": 0.0, "end": 1.0, "text": "chỉ họ"}])

        assert len(merged) == 1
        assert merged[0]["speaker"] == "Họ"

    def test_original_segment_fields_are_preserved(self):
        merged = merge_speaker_segments([{"start": 1.0, "end": 2.0, "text": "x"}], [])

        assert merged[0]["start"] == 1.0
        assert merged[0]["end"] == 2.0

    def test_labels_can_be_overridden(self):
        merged = merge_speaker_segments(
            [{"start": 0.0, "end": 1.0, "text": "a"}], [], me_label="Me", them_label="Them"
        )

        assert merged[0]["speaker"] == "Me"


class TestTranscriptFormatting:

    def test_consecutive_lines_from_one_speaker_collapse(self):
        segments = [
            {"start": 0.0, "text": "Câu một", "speaker": "Tôi"},
            {"start": 1.0, "text": "Câu hai", "speaker": "Tôi"},
            {"start": 2.0, "text": "Trả lời", "speaker": "Họ"},
        ]

        assert format_labelled_transcript(segments) == (
            "[Tôi] Câu một Câu hai\n[Họ] Trả lời"
        )

    def test_speaker_changes_start_a_new_line(self):
        segments = [
            {"start": 0.0, "text": "a", "speaker": "Tôi"},
            {"start": 1.0, "text": "b", "speaker": "Họ"},
            {"start": 2.0, "text": "c", "speaker": "Tôi"},
        ]

        assert format_labelled_transcript(segments).count("\n") == 2

    def test_blank_segments_are_dropped(self):
        segments = [
            {"start": 0.0, "text": "   ", "speaker": "Tôi"},
            {"start": 1.0, "text": "thật", "speaker": "Tôi"},
        ]

        assert format_labelled_transcript(segments) == "[Tôi] thật"

    def test_no_segments_yields_an_empty_string(self):
        assert format_labelled_transcript([]) == ""


class TestEventParsing:

    def test_a_helper_event_is_decoded(self):
        event = parse_event('{"event":"stopped","seconds":12.5,"silent":false}')

        assert event["event"] == "stopped"
        assert event["seconds"] == 12.5

    def test_junk_lines_are_ignored(self):
        assert parse_event("dyld: some warning") is None
        assert parse_event("") is None
        assert parse_event("   ") is None

    def test_a_json_array_is_rejected(self):
        assert parse_event("[1,2,3]") is None


class TestDirectoryNaming:

    def test_the_name_carries_the_date_and_time(self):
        assert meeting_dir_name(datetime(2026, 7, 30, 14, 0)) == "2026-07-30-1400"

    def test_two_meetings_in_the_same_minute_do_not_collide(self, tmp_path):
        first = unique_dir(str(tmp_path), "2026-07-30-1400")
        os.makedirs(first)

        second = unique_dir(str(tmp_path), "2026-07-30-1400")

        assert second != first
        assert second.endswith("-2")


class TestAvailability:

    def test_a_missing_helper_is_reported_with_the_path(self, tmp_path):
        recorder = MeetingRecorder(helper_path=str(tmp_path / "nope"), base_dir=str(tmp_path))

        assert recorder.is_available() is False
        assert "setup.sh" in recorder.unavailable_reason()

    def test_starting_without_the_helper_raises_rather_than_recording_nothing(self, tmp_path):
        recorder = MeetingRecorder(helper_path=str(tmp_path / "nope"), base_dir=str(tmp_path))

        with pytest.raises(RuntimeError, match="setup.sh"):
            recorder.start()

    def test_stopping_when_idle_raises(self, tmp_path):
        recorder = MeetingRecorder(helper_path=str(tmp_path / "nope"), base_dir=str(tmp_path))

        with pytest.raises(RuntimeError, match="no recording"):
            recorder.stop()

    def test_probe_reports_unavailable_instead_of_crashing(self, tmp_path):
        recorder = MeetingRecorder(helper_path=str(tmp_path / "nope"), base_dir=str(tmp_path))

        assert recorder.probe() == {"in_call": False, "available": False}
