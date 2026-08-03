import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "desktop"))

import menubar


class TestStatusLine:
    """What the menu bar says is the only signal that capture is alive."""

    def test_a_running_recording_shows_its_length(self):
        assert menubar.status_title({"recording": True, "elapsed": 754}) == "Đang ghi — 12:34"

    def test_the_icon_marks_a_recording(self):
        assert menubar.status_icon({"recording": True}) == menubar.RECORDING_ICON

    def test_processing_is_distinguished_from_idle(self):
        state = {"recording": False, "status": "đang tóm tắt"}

        assert menubar.status_title(state) == "đang tóm tắt"
        assert menubar.status_icon(state) == menubar.WORKING_ICON

    def test_an_idle_app_says_so(self):
        state = {"recording": False, "status": "idle", "available": True}

        assert menubar.status_title(state) == "Chưa ghi"
        assert menubar.status_icon(state) == menubar.IDLE_ICON

    def test_a_call_in_progress_is_announced_before_recording_starts(self):
        # There is a 20s wait before capture begins; without this the menu looks
        # broken for those 20 seconds.
        state = {"recording": False, "status": "idle", "available": True, "in_call": True}

        assert "sắp tự ghi" in menubar.status_title(state)

    def test_an_unavailable_recorder_explains_itself(self):
        state = {"recording": False, "status": "idle", "available": False,
                 "unavailable_reason": "recorder helper not built"}

        assert menubar.status_title(state) == "recorder helper not built"

    def test_a_dead_server_is_reported_rather_than_shown_as_idle(self):
        assert menubar.status_title({}) == "Chưa kết nối được"

    def test_the_record_item_flips_with_the_state(self):
        assert menubar.record_item_title({"recording": False}) == "Ghi ngay"
        assert menubar.record_item_title({"recording": True}) == "Dừng và tạo biên bản"


class TestElapsed:

    def test_seconds_are_padded(self):
        assert menubar.format_elapsed(5) == "00:05"

    def test_minutes_roll_over(self):
        assert menubar.format_elapsed(61) == "01:01"

    def test_an_hour_keeps_counting_in_minutes(self):
        assert menubar.format_elapsed(3661) == "61:01"

    def test_missing_time_reads_as_zero(self):
        assert menubar.format_elapsed(None) == "00:00"


class TestLoginItem:

    def test_the_agent_opens_the_bundle_not_the_script(self, tmp_path, monkeypatch):
        # Launching the bundle keeps its Info.plist in play, which is what lets
        # the app reach the microphone at all.
        plist = menubar.launch_agent_plist("/Users/x/Applications/Audio2Text.app")

        assert "/usr/bin/open" in plist
        assert "Audio2Text.app" in plist
        assert "<key>RunAtLoad</key>" in plist

    def test_enabling_writes_the_agent(self, tmp_path, monkeypatch):
        path = tmp_path / "LaunchAgents" / "com.climbfactory.audio2text.plist"
        monkeypatch.setattr(menubar, "launch_agent_path", lambda: str(path))

        assert menubar.set_login_item(True, "/x/Audio2Text.app") is True
        assert path.exists()

    def test_disabling_removes_it(self, tmp_path, monkeypatch):
        path = tmp_path / "com.climbfactory.audio2text.plist"
        path.write_text("x", encoding="utf-8")
        monkeypatch.setattr(menubar, "launch_agent_path", lambda: str(path))

        assert menubar.set_login_item(False, "/x/Audio2Text.app") is False
        assert not path.exists()

    def test_disabling_when_absent_is_not_an_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(menubar, "launch_agent_path", lambda: str(tmp_path / "absent.plist"))

        assert menubar.set_login_item(False, "/x/Audio2Text.app") is False

    def test_the_agent_lives_where_launchd_looks(self):
        assert menubar.launch_agent_path().endswith(
            "Library/LaunchAgents/com.climbfactory.audio2text.plist"
        )


class TestApi:
    """A dead server must degrade the menu, never crash the app."""

    def test_an_unreachable_server_yields_an_empty_status(self):
        api = menubar.Api("http://127.0.0.1:1", timeout=0.2)

        assert api.status() == {}

    def test_actions_against_a_dead_server_do_not_raise(self):
        api = menubar.Api("http://127.0.0.1:1", timeout=0.2)

        assert api.start() == {}
        assert api.stop() == {}
        assert api.set_auto(True) == {}

    def test_the_meetings_folder_falls_back_to_the_default(self, monkeypatch):
        monkeypatch.delenv("A2T_MEETINGS_DIR", raising=False)
        api = menubar.Api("http://127.0.0.1:1", timeout=0.2)

        assert api.meetings_dir() == os.path.expanduser("~/Meetings")

    def test_the_meetings_folder_honours_the_override(self, monkeypatch):
        monkeypatch.setenv("A2T_MEETINGS_DIR", "/tmp/Cuochop")
        api = menubar.Api("http://127.0.0.1:1", timeout=0.2)

        assert api.meetings_dir() == "/tmp/Cuochop"


class TestMeetingReadySignal:
    """The menu bar is what announces a finished meeting.

    Banner notifications belong to whichever bundle posted them, macOS decides
    that from the process image, and CPython re-execs itself into Python.app —
    so they arrived as an unauthorised "Python" prompt that did nothing when
    clicked. The menu bar has no such problem.
    """

    def test_a_finished_meeting_is_announced(self):
        report = {"directory": "/m/2026-07-31-0810"}

        assert menubar.unopened_meeting(report, opened="") == "/m/2026-07-31-0810"

    def test_the_same_meeting_is_not_announced_twice(self):
        report = {"directory": "/m/a"}

        assert menubar.unopened_meeting(report, opened="/m/a") == ""

    def test_a_later_meeting_is_announced_again(self):
        assert menubar.unopened_meeting({"directory": "/m/b"}, opened="/m/a") == "/m/b"

    def test_nothing_finished_means_nothing_to_announce(self):
        assert menubar.unopened_meeting(None, opened="") == ""
        assert menubar.unopened_meeting({}, opened="") == ""

    def test_the_icon_changes_so_it_is_noticed(self):
        assert menubar.status_icon({}, ready=True) == menubar.READY_ICON
        assert menubar.status_icon({}, ready=False) == menubar.IDLE_ICON

    def test_recording_outranks_a_waiting_result(self):
        # Whatever is happening now matters more than what already finished.
        assert menubar.status_icon({"recording": True}, ready=True) == menubar.RECORDING_ICON

    def test_work_in_progress_outranks_a_waiting_result(self):
        state = {"status": "đang tóm tắt"}

        assert menubar.status_icon(state, ready=True) == menubar.WORKING_ICON

    def test_the_menu_says_what_came_out(self):
        state = {"available": True, "last": {"has_speech": True, "segments": 248}}

        assert "248" in menubar.status_title(state, ready=True)

    def test_the_menu_line_names_the_meeting(self):
        title = menubar.ready_item_title("/Users/x/Meetings/2026-07-31-0810-hop-tuan")

        assert "2026-07-31-0810-hop-tuan" in title


class TestCompletionNotice:
    """Notifications used to be posted with osascript, which made them belong to
    Script Editor: clicking one opened Script Editor and showed nothing. They now
    come from inside the bundle, and this is the text they carry."""

    def test_a_finished_meeting_reports_its_size(self):
        report = {"has_speech": True, "segments": 248}

        assert "248" in menubar.outcome_text(report)

    def test_a_failed_summary_says_the_transcript_survived(self):
        report = {"has_speech": True, "segments": 10, "summary_error": "rate limited"}

        assert "biên bản" in menubar.outcome_text(report)

    def test_a_failed_translation_is_distinguished(self):
        report = {"has_speech": True, "segments": 10, "translate_error": "boom"}

        assert "dịch" in menubar.outcome_text(report)

    def test_silence_is_reported_as_silence(self):
        assert "không có tiếng nói" in menubar.outcome_text({"has_speech": False})

    def test_a_crashed_pipeline_carries_its_error(self):
        assert "boom" in menubar.outcome_text({"error": "boom"})

    def test_an_empty_report_does_not_crash(self):
        assert menubar.outcome_text({}) != ""
        assert menubar.outcome_text(None) != ""
