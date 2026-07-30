import os

import pytest

import server


@pytest.fixture
def meetings_dir(tmp_path, monkeypatch):
    base = tmp_path / "Meetings"
    base.mkdir()
    monkeypatch.setattr(server.recorder, "base_dir", str(base))
    return base


@pytest.fixture(autouse=True)
def idle_state():
    """Every test starts from a clean recorder state."""
    before = dict(server._meeting_state)
    server._meeting_state.update(recording=False, directory=None, status="idle")
    yield
    server._meeting_state.clear()
    server._meeting_state.update(before)


class TestProviderPreference:

    def test_claude_outranks_the_local_model_by_default(self, monkeypatch):
        # It is better and costs nothing extra on a subscription that is
        # already paid for.
        monkeypatch.setattr(server.claude_provider, "is_available", lambda: True)
        monkeypatch.setattr(server.ollama_provider, "is_available", lambda: True)

        assert server._get_active_provider().provider_name() == "claude-cli"

    def test_an_explicit_choice_is_honoured(self, monkeypatch):
        monkeypatch.setattr(server.claude_provider, "is_available", lambda: True)
        monkeypatch.setattr(server.ollama_provider, "is_available", lambda: True)

        assert server._get_active_provider("ollama").provider_name() == "ollama"

    def test_it_falls_back_when_claude_is_missing(self, monkeypatch):
        monkeypatch.setattr(server.claude_provider, "is_available", lambda: False)
        monkeypatch.setattr(server.ollama_provider, "is_available", lambda: True)

        assert server._get_active_provider().provider_name() == "ollama"

    def test_no_provider_at_all_returns_none(self, monkeypatch):
        for provider in (server.claude_provider, server.ollama_provider, server.api_provider):
            monkeypatch.setattr(provider, "is_available", lambda: False)

        assert server._get_active_provider() is None


class TestRecordingGuards:

    def test_starting_twice_is_refused(self):
        server._meeting_state["recording"] = True

        assert "already running" in server.meeting_start(server.MeetingStartRequest())["error"]

    def test_stopping_while_idle_is_refused(self):
        assert "no recording" in server.meeting_stop()["error"]

    def test_a_start_failure_is_reported_not_raised(self, monkeypatch):
        def explode():
            raise RuntimeError("recorder helper not built — run ./setup.sh")

        monkeypatch.setattr(server.recorder, "start", explode)

        assert "setup.sh" in server.meeting_start(server.MeetingStartRequest())["error"]

    def test_the_state_stays_idle_after_a_failed_start(self, monkeypatch):
        monkeypatch.setattr(server.recorder, "start", lambda: (_ for _ in ()).throw(RuntimeError("nope")))

        server.meeting_start(server.MeetingStartRequest())

        assert server._meeting_state["recording"] is False


class TestMeetingListing:

    def test_finished_meetings_are_listed_newest_first(self, meetings_dir):
        for name in ("2026-07-28-0900", "2026-07-30-1400"):
            (meetings_dir / name).mkdir()
            (meetings_dir / name / "transcript.txt").write_text("x", encoding="utf-8")

        names = [m["name"] for m in server.meeting_list()["meetings"]]

        assert names == ["2026-07-30-1400", "2026-07-28-0900"]

    def test_a_meeting_without_a_summary_is_flagged(self, meetings_dir):
        (meetings_dir / "2026-07-30-1400").mkdir()
        (meetings_dir / "2026-07-30-1400" / "transcript.txt").write_text("x", encoding="utf-8")

        entry = server.meeting_list()["meetings"][0]

        assert entry["has_transcript"] is True
        assert entry["has_summary"] is False

    def test_a_missing_meetings_folder_is_not_an_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(server.recorder, "base_dir", str(tmp_path / "absent"))

        assert server.meeting_list() == {"meetings": []}

    def test_stray_files_are_skipped(self, meetings_dir):
        (meetings_dir / ".DS_Store").write_text("junk", encoding="utf-8")

        assert server.meeting_list()["meetings"] == []


class TestMeetingRead:

    def test_a_summary_is_returned(self, meetings_dir):
        directory = meetings_dir / "2026-07-30-1400"
        directory.mkdir()
        (directory / "summary.md").write_text("Ba quyết định", encoding="utf-8")

        assert server.meeting_read(str(directory))["content"] == "Ba quyết định"

    def test_the_transcript_can_be_asked_for(self, meetings_dir):
        directory = meetings_dir / "2026-07-30-1400"
        directory.mkdir()
        (directory / "transcript.txt").write_text("[Tôi] chào", encoding="utf-8")

        assert server.meeting_read(str(directory), "transcript")["content"] == "[Tôi] chào"

    def test_escaping_the_meetings_folder_is_refused(self, meetings_dir):
        # Without this the endpoint reads any file on the machine that happens
        # to be called summary.md.
        result = server.meeting_read(str(meetings_dir / ".." / ".." / "etc"))

        assert "outside" in result["error"]

    def test_an_absolute_path_elsewhere_is_refused(self, meetings_dir):
        assert "outside" in server.meeting_read("/etc")["error"]

    def test_an_unknown_artefact_is_refused(self, meetings_dir):
        directory = meetings_dir / "2026-07-30-1400"
        directory.mkdir()

        assert "unknown artefact" in server.meeting_read(str(directory), "passwd")["error"]

    def test_a_missing_file_is_reported(self, meetings_dir):
        directory = meetings_dir / "2026-07-30-1400"
        directory.mkdir()

        assert "not found" in server.meeting_read(str(directory))["error"]


class TestAutoToggle:

    def test_auto_capture_can_be_switched_off(self):
        try:
            assert server.meeting_auto(False) == {"auto": False}
            assert server._meeting_state["auto"] is False
        finally:
            server.meeting_auto(True)

    def test_status_reports_whether_capture_is_possible(self):
        status = server.meeting_status()

        assert "available" in status
        assert "recording" in status
