import os
import sys

import pytest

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


class TestStatusItemInstall:
    """install() has to survive being called, and the tests never checked.

    Everything above this class tests a pure function, on the reasoning that the
    AppKit wiring is too thin to be worth it. It was not: a call to a method that
    had been deleted, left behind in refresh_, made install() raise every single
    time. launcher.py caught the exception and printed it to a stderr that goes
    nowhere when the app is launched from its bundle, so the status item silently
    stopped existing for ten days. One assertion here would have caught it.
    """

    # Module scope because install() defines an Objective-C class, and PyObjC
    # registers those by name in a process-wide runtime: a second call raises
    # "MenuController is overriding existing Objective-C class". The app only
    # ever calls it once, so the limitation is the test's problem, not the code's.
    @pytest.fixture(scope="module")
    def controller(self):
        pytest.importorskip("AppKit")

        # A dead port, so the whole first refresh runs against an empty status —
        # which is also the state the menu has to degrade into gracefully.
        api = menubar.Api("http://127.0.0.1:1", timeout=0.2)
        controller = menubar.install(api, None, "/x/Audio2Text.app", lambda: None)

        yield controller

        menubar.remove(controller)

    def test_removing_it_again_is_safe(self, controller):
        # remove() runs when an item turns out never to have been drawn, and it
        # has to cope with having nothing to remove.
        menubar.remove(None)

    def test_the_status_item_is_built(self, controller):
        assert controller is not None

    def test_the_first_refresh_completes(self, controller):
        # install() runs refresh_ once before returning, so a title that has been
        # filled in is proof the whole method ran rather than raising halfway.
        assert controller.recordItem.title() == "Ghi ngay"
        assert controller.statusItem.title() == "Chưa kết nối được"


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

    def test_a_login_launch_asks_for_no_window(self, tmp_path, monkeypatch):
        # Everything after --args reaches the app. Environment variables would
        # not: `open` starts the bundle in a fresh LaunchServices context.
        plist = menubar.launch_agent_plist("/Users/x/Applications/Audio2Text.app")

        assert "<string>--args</string>" in plist
        assert "<string>--background</string>" in plist
        assert plist.index("--args") < plist.index("--background")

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
