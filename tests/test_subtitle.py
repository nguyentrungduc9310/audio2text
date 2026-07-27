from core.subtitle import format_time, generate_srt


class TestFormatTime:

    def test_formats_hours_minutes_seconds_millis(self):
        assert format_time(3723.456) == "01:02:03,456"

    def test_negative_times_clamp_to_zero(self):
        assert format_time(-1.0) == "00:00:00,000"

    def test_millisecond_rounding_does_not_overflow(self):
        assert format_time(1.9999) == "00:00:02,000"


class TestGenerateSrt:

    def test_numbers_cues_sequentially(self):
        srt = generate_srt([
            {"start": 0.0, "end": 1.0, "text": "one"},
            {"start": 1.0, "end": 2.0, "text": "two"},
        ])

        assert srt.startswith("1\n00:00:00,000 --> 00:00:01,000\none\n\n2\n")

    def test_backwards_timestamps_are_clamped(self):
        # The old chunked path emitted cues that jumped 30s back at every seam,
        # which makes players drop the rest of the file.
        srt = generate_srt([
            {"start": 598.0, "end": 600.0, "text": "first"},
            {"start": 570.0, "end": 576.4, "text": "second"},
        ])

        assert "00:10:00,000 --> 00:10:00,000\nsecond" in srt

    def test_empty_segments_are_skipped_without_gaps_in_numbering(self):
        srt = generate_srt([
            {"start": 0.0, "end": 1.0, "text": "one"},
            {"start": 1.0, "end": 2.0, "text": "   "},
            {"start": 2.0, "end": 3.0, "text": "three"},
        ])

        assert "\n1\n" not in srt[1:]
        assert srt.count(" --> ") == 2
        assert "2\n00:00:02,000 --> 00:00:03,000\nthree" in srt

    def test_no_segments_yields_empty_string(self):
        assert generate_srt([]) == ""
