from core.asr_backend import windows_from_speech

SR = 16000


def speech(*ranges):
    return [{"start": int(a * SR), "end": int(b * SR)} for a, b in ranges]


def seconds(windows):
    return [(round(a / SR, 2), round(b / SR, 2)) for a, b in windows]


class TestCoverage:
    """Windows tile the timeline: silence is a cut point, never dropped audio."""

    def test_windows_are_contiguous_and_cover_everything(self):
        regions = speech((0, 50), (51, 100), (101, 150), (151, 200))
        windows = windows_from_speech(regions, 200 * SR, 60 * SR)

        assert windows[0][0] == 0
        assert windows[-1][1] == 200 * SR

        for (_, end), (next_start, _) in zip(windows, windows[1:]):
            assert end == next_start

    def test_no_window_is_empty(self):
        regions = speech((0, 30), (30.1, 60), (60.1, 90))
        windows = windows_from_speech(regions, 90 * SR, 30 * SR)

        assert all(b > a for a, b in windows)


class TestCutPlacement:

    def test_cuts_land_between_speech_regions(self):
        # A 2s gap between 60s and 62s: the cut belongs at its midpoint.
        regions = speech((0, 60), (62, 120))
        windows = windows_from_speech(regions, 120 * SR, 50 * SR)

        assert seconds(windows) == [(0.0, 61.0), (61.0, 120.0)]

    def test_windows_are_at_least_the_target_length(self):
        regions = speech(*[(i * 10, i * 10 + 9) for i in range(20)])
        windows = windows_from_speech(regions, 200 * SR, 60 * SR)

        # The trailing remainder is whatever is left, so exclude it.
        for a, b in windows[:-1]:
            assert b - a >= 60 * SR

    def test_a_single_long_region_is_not_split(self):
        # Continuous speech with no pause has nowhere safe to cut.
        regions = speech((0, 600))
        windows = windows_from_speech(regions, 600 * SR, 60 * SR)

        assert windows == [(0, 600 * SR)]


class TestDegenerateInput:

    def test_no_speech_detected_falls_back_to_one_window(self):
        assert windows_from_speech([], 300 * SR, 60 * SR) == [(0, 300 * SR)]

    def test_empty_audio_yields_no_windows(self):
        assert windows_from_speech(speech((0, 1)), 0, 60 * SR) == []

    def test_a_zero_target_falls_back_to_one_window(self):
        regions = speech((0, 10), (11, 20))

        assert windows_from_speech(regions, 20 * SR, 0) == [(0, 20 * SR)]

    def test_a_cut_at_the_very_end_is_not_emitted(self):
        # Would otherwise produce a trailing zero-length window.
        regions = speech((0, 99), (99.5, 100))
        windows = windows_from_speech(regions, 100 * SR, 60 * SR)

        assert all(b > a for a, b in windows)
        assert windows[-1][1] == 100 * SR
