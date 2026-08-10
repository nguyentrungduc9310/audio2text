import os
import time

import pytest

import server
from core import meeting_kind as meeting_kinds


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


class TestGlossaryEndpoints:

    @pytest.fixture(autouse=True)
    def store_in_tmp(self, tmp_path, monkeypatch):
        monkeypatch.setenv("A2T_GLOSSARY_PATH", str(tmp_path / "glossary.json"))

    def test_saving_text_and_reading_it_back(self):
        server.glossary_save(server.GlossaryRequest(text="田中さん=Tanaka-san"))

        assert server.glossary_get()["glossary"] == {"田中さん": "Tanaka-san"}

    def test_the_text_form_is_returned_for_the_editor(self):
        server.glossary_save(server.GlossaryRequest(glossary={"a": "b"}))

        assert server.glossary_get()["text"] == "a=b"

    def test_an_empty_store_reads_as_empty(self):
        assert server.glossary_get() == {"glossary": {}, "text": "", "count": 0}

    def test_a_dict_payload_is_accepted_directly(self):
        result = server.glossary_save(server.GlossaryRequest(glossary={"x": "y", "z": "z"}))

        assert result["count"] == 2

    def test_the_saved_glossary_reaches_an_automatic_recording(self, monkeypatch):
        # Auto-capture never opens the sidebar. Before this, every automatic
        # recording ran with no glossary at all.
        server.glossary_save(server.GlossaryRequest(text="田中さん=Tanaka-san"))
        server._meeting_options = server.MeetingStartRequest()

        captured = {}

        def fake_pipeline(**kwargs):
            captured.update(kwargs)
            return {"directory": kwargs["directory"]}

        monkeypatch.setattr(server, "process_meeting", fake_pipeline)
        monkeypatch.setattr(server.recorder, "stop", lambda: {
            "directory": "/tmp/x", "them_path": None, "me_path": None, "duration": 1.0,
        })
        server._meeting_state["recording"] = True

        server._finish_recording("test")
        for _ in range(50):
            if captured:
                break
            time.sleep(0.05)

        assert captured.get("glossary") == {"田中さん": "Tanaka-san"}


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


class TestMeetingChat:
    """Asking about a meeting must read only meetings."""

    def test_a_meeting_is_read_back_for_questioning(self, meetings_dir):
        directory = meetings_dir / "2026-07-31-0810"
        directory.mkdir()
        (directory / "transcript.txt").write_text("コンディショングラフの話", encoding="utf-8")
        (directory / "summary.md").write_text("Bàn về biểu đồ thể trạng", encoding="utf-8")

        documents = server._meeting_documents(str(directory))

        assert "コンディショングラフ" in documents
        assert "Bàn về biểu đồ thể trạng" in documents

    def test_the_summary_comes_before_the_transcript(self, meetings_dir):
        # The model reads the short version first and uses the long one to check.
        directory = meetings_dir / "m"
        directory.mkdir()
        (directory / "transcript.txt").write_text("dài", encoding="utf-8")
        (directory / "summary.md").write_text("ngắn", encoding="utf-8")

        documents = server._meeting_documents(str(directory))

        assert documents.index("ngắn") < documents.index("dài")

    def test_a_folder_outside_the_meetings_directory_is_refused(self, meetings_dir):
        assert server._meeting_documents("/etc") is None

    def test_traversal_out_of_the_meetings_directory_is_refused(self, meetings_dir):
        assert server._meeting_documents(str(meetings_dir / ".." / "..")) is None

    def test_a_meeting_with_no_files_yields_nothing(self, meetings_dir):
        directory = meetings_dir / "empty"
        directory.mkdir()

        assert server._meeting_documents(str(directory)) is None

    def test_a_transcript_alone_is_enough_to_ask_about(self, meetings_dir):
        directory = meetings_dir / "m"
        directory.mkdir()
        (directory / "transcript.txt").write_text("chỉ có biên bản", encoding="utf-8")

        assert "chỉ có biên bản" in server._meeting_documents(str(directory))


class TestFolderAndHandoff:
    """The two buttons in a meeting card. Both take a path from the browser, so
    both are guarded the same way as reading a meeting."""

    def _meeting(self, meetings_dir, kind="feedback"):
        directory = meetings_dir / "2026-08-03-0900-hop"
        directory.mkdir()
        (directory / "transcript.txt").write_text("[Họ] Màn hình lưu bị lỗi", encoding="utf-8")
        (directory / "summary.md").write_text("## Danh sách vấn đề\n1. Lưu không chạy",
                                              encoding="utf-8")
        (directory / "meta.json").write_text(f'{{"kind": "{kind}"}}', encoding="utf-8")
        return directory

    def test_a_meeting_folder_resolves(self, meetings_dir):
        directory = self._meeting(meetings_dir)

        assert server._meeting_dir(str(directory)) == os.path.realpath(str(directory))

    def test_a_folder_outside_the_meetings_directory_is_refused(self, meetings_dir):
        assert server._meeting_dir("/etc") is None

    def test_traversal_is_refused(self, meetings_dir):
        assert server._meeting_dir(str(meetings_dir / ".." / "..")) is None

    def test_a_folder_that_is_not_there_is_refused(self, meetings_dir):
        assert server._meeting_dir(str(meetings_dir / "khong-co")) is None

    def test_the_handoff_leads_with_the_task_for_this_kind(self, meetings_dir):
        directory = self._meeting(meetings_dir, kind="feedback")

        text = server._handoff_text(str(directory))

        assert text.startswith(meeting_kinds.handoff_task("feedback"))

    def test_the_handoff_carries_the_whole_meeting(self, meetings_dir):
        directory = self._meeting(meetings_dir)

        text = server._handoff_text(str(directory))

        assert "Danh sách vấn đề" in text
        assert "Màn hình lưu bị lỗi" in text

    def test_the_handoff_names_the_meeting(self, meetings_dir):
        directory = self._meeting(meetings_dir)

        assert "2026-08-03-0900-hop" in server._handoff_text(str(directory))

    def test_a_meeting_recorded_before_kinds_existed_is_classified_once(
        self, meetings_dir, monkeypatch
    ):
        # Re-running the whole pipeline over an old meeting to learn its kind
        # would be absurd, so it is worked out here and kept.
        directory = self._meeting(meetings_dir)
        (directory / "meta.json").unlink()
        monkeypatch.setattr(server, "_get_active_provider", lambda *a, **k: None)

        text = server._handoff_text(str(directory))

        assert text.startswith(meeting_kinds.handoff_task("general"))
        assert server.read_meta(str(directory))["kind"] == "general"

    def test_a_recorded_kind_is_not_worked_out_again(self, meetings_dir, monkeypatch):
        directory = self._meeting(meetings_dir, kind="feedback")

        def explode(*a, **k):
            raise AssertionError("should not classify a meeting that already knows")

        monkeypatch.setattr(meeting_kinds, "classify", explode)

        assert server._handoff_text(str(directory)).startswith(
            meeting_kinds.handoff_task("feedback")
        )

    def test_a_folder_outside_yields_no_handoff(self, meetings_dir):
        assert server._handoff_text("/etc") is None


class TestChatSessions:
    """A follow-up question should not drag the transcript along behind it.

    Resending it measured 19k fresh tokens a turn against 710 when the meeting
    stays in a claude session, so what decides between the two matters.
    """

    @pytest.fixture(autouse=True)
    def empty_store(self):
        server._chat_sessions.clear()
        yield
        server._chat_sessions.clear()

    def test_the_first_question_has_nothing_to_continue(self):
        assert server._chat_session("/m/a", fresh=True) is None

    def test_a_follow_up_continues_the_session_just_stored(self):
        server._remember_chat_session("/m/a", "sid-1", continued=False)

        assert server._chat_session("/m/a", fresh=False) == "sid-1"

    def test_clearing_the_conversation_abandons_the_session(self):
        # "Xoá hội thoại" empties the history, and the model must forget too —
        # otherwise the next question is answered in light of the old ones.
        server._remember_chat_session("/m/a", "sid-1", continued=False)

        assert server._chat_session("/m/a", fresh=True) is None
        assert server._chat_session("/m/a", fresh=False) is None

    def test_meetings_do_not_share_a_session(self):
        server._remember_chat_session("/m/a", "sid-a", continued=False)

        assert server._chat_session("/m/b", fresh=False) is None

    def test_a_long_conversation_starts_over(self):
        # The session grows by one exchange a turn and nothing prunes it, so
        # the transcript is resent once rather than carrying an endless tail.
        server._remember_chat_session("/m/a", "sid-1", continued=False)
        for _ in range(server.MAX_SESSION_TURNS - 1):
            server._remember_chat_session("/m/a", "sid-1", continued=True)

        assert server._chat_session("/m/a", fresh=False) is None

    def test_a_new_session_resets_the_turn_count(self):
        server._remember_chat_session("/m/a", "old", continued=False)
        for _ in range(server.MAX_SESSION_TURNS):
            server._remember_chat_session("/m/a", "old", continued=True)
        server._remember_chat_session("/m/a", "new", continued=False)

        assert server._chat_session("/m/a", fresh=False) == "new"


class TestChatPrompt:

    def test_the_meeting_and_the_question_both_go_in(self):
        prompt = server._chat_prompt("=== BIÊN BẢN ===\nnội dung", [], "Ai chủ trì?")

        assert "nội dung" in prompt
        assert "Ai chủ trì?" in prompt

    def test_earlier_turns_are_replayed_for_providers_without_sessions(self):
        history = [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"}]

        prompt = server._chat_prompt("biên bản", history, "Q2")

        assert "Q1" in prompt and "A1" in prompt

    def test_only_the_last_six_turns_are_replayed(self):
        history = [{"role": "user", "content": f"Q{i}"} for i in range(10)]

        prompt = server._chat_prompt("biên bản", history, "mới")

        assert "Q9" in prompt
        assert "Q3" not in prompt

    def test_no_history_adds_no_empty_heading(self):
        assert "HỎI ĐÁP TRƯỚC ĐÓ" not in server._chat_prompt("biên bản", [], "Q")


class TestContextEndpoints:

    @pytest.fixture(autouse=True)
    def store_in_tmp(self, tmp_path, monkeypatch):
        monkeypatch.setenv("A2T_CONTEXT_PATH", str(tmp_path / "context.md"))

    def test_saving_and_reading_the_context(self):
        server.context_save(server.ContextRequest(text="Dự án Condition Graph"))

        assert server.context_get()["text"] == "Dự án Condition Graph"

    def test_an_empty_store_reads_as_empty(self):
        assert server.context_get() == {"text": "", "chars": 0}

    def test_the_saved_context_reaches_an_automatic_recording(self, monkeypatch):
        server.context_save(server.ContextRequest(text="Dự án Condition Graph"))
        server._meeting_options = server.MeetingStartRequest()

        captured = {}

        def fake_pipeline(**kwargs):
            captured.update(kwargs)
            return {"directory": kwargs["directory"]}

        monkeypatch.setattr(server, "process_meeting", fake_pipeline)
        monkeypatch.setattr(server.recorder, "stop", lambda: {
            "directory": "/tmp/x", "them_path": None, "me_path": None, "duration": 1.0,
        })
        server._meeting_state["recording"] = True

        server._finish_recording("test")
        for _ in range(50):
            if captured:
                break
            time.sleep(0.05)

        assert captured.get("context") == "Dự án Condition Graph"


class TestReadAloud:

    @pytest.fixture(autouse=True)
    def idle_job(self):
        """One job exists process-wide, so every test starts from idle."""
        server._tts_job.update(directory=None, state="idle", done=0, total=0,
                               error=None, started=0.0)
        yield
        server._tts_job.update(directory=None, state="idle", done=0, total=0,
                               error=None, started=0.0)

    def _meeting(self, meetings_dir, name, summary="Xin chào."):
        folder = meetings_dir / name
        folder.mkdir()
        if summary is not None:
            (folder / "summary.md").write_text(summary, encoding="utf-8")
        return folder

    def test_it_refuses_a_folder_outside_the_meetings_base(self, meetings_dir):
        result = server.meeting_tts(server.MeetingTTSRequest(directory="/etc"))

        assert result["ok"] is False

    def test_a_missing_summary_is_reported(self, meetings_dir):
        folder = self._meeting(meetings_dir, "2026-08-10-0802", summary=None)

        result = server.meeting_tts(server.MeetingTTSRequest(directory=str(folder)))

        assert result["ok"] is False and "summary" in result["error"]

    def test_a_cached_file_is_ready_without_synthesising(self, meetings_dir,
                                                        monkeypatch):
        folder = self._meeting(meetings_dir, "2026-08-10-0801")
        monkeypatch.setattr(server.tts, "cached_speech", lambda *a: "x.m4a")
        monkeypatch.setattr(server.threading, "Thread", _no_thread)

        result = server.meeting_tts(server.MeetingTTSRequest(directory=str(folder)))

        assert result["state"] == "ready"

    def test_a_missing_voice_is_reported_rather_than_started(self, meetings_dir,
                                                             monkeypatch):
        folder = self._meeting(meetings_dir, "2026-08-10-0804")
        monkeypatch.setattr(server.tts, "cached_speech", lambda *a: None)
        monkeypatch.setattr(server.tts, "voice_available",
                            lambda: "chưa cài giọng đọc")
        monkeypatch.setattr(server.threading, "Thread", _no_thread)

        result = server.meeting_tts(server.MeetingTTSRequest(directory=str(folder)))

        assert result["ok"] is False and "chưa cài" in result["error"]

    def test_a_second_meeting_is_refused_while_one_is_running(self, meetings_dir,
                                                              monkeypatch):
        # Two models at once would be 4.8 GB.
        first = self._meeting(meetings_dir, "2026-08-10-0805")
        second = self._meeting(meetings_dir, "2026-08-10-0806")
        monkeypatch.setattr(server.tts, "cached_speech", lambda *a: None)
        monkeypatch.setattr(server.tts, "voice_available", lambda: None)
        monkeypatch.setattr(server.threading, "Thread", _no_thread)

        server.meeting_tts(server.MeetingTTSRequest(directory=str(first)))
        result = server.meeting_tts(server.MeetingTTSRequest(directory=str(second)))

        assert result["ok"] is False and "đang đọc" in result["error"]

    def test_asking_twice_for_the_same_meeting_does_not_start_twice(
            self, meetings_dir, monkeypatch):
        folder = self._meeting(meetings_dir, "2026-08-10-0807")
        started = []
        monkeypatch.setattr(server.tts, "cached_speech", lambda *a: None)
        monkeypatch.setattr(server.tts, "voice_available", lambda: None)
        monkeypatch.setattr(server.threading, "Thread",
                            lambda **kw: started.append(kw) or _Noop())

        server.meeting_tts(server.MeetingTTSRequest(directory=str(folder)))
        result = server.meeting_tts(server.MeetingTTSRequest(directory=str(folder)))

        assert result["state"] == "running" and len(started) == 1

    def test_status_of_an_untouched_meeting_is_idle(self, meetings_dir):
        folder = self._meeting(meetings_dir, "2026-08-10-0803")

        assert server.meeting_tts_status(str(folder))["state"] == "idle"

    def test_status_reports_progress_of_the_running_job(self, meetings_dir):
        folder = self._meeting(meetings_dir, "2026-08-10-0808")
        server._tts_job.update(directory=str(folder), state="running", done=3,
                               total=20)

        state = server.meeting_tts_status(str(folder))

        assert (state["state"], state["done"], state["total"]) == ("running", 3, 20)

    def test_a_failure_reaches_the_status_endpoint(self, meetings_dir,
                                                  monkeypatch):
        folder = self._meeting(meetings_dir, "2026-08-10-0809")
        server._tts_job.update(directory=str(folder), state="running")
        monkeypatch.setattr(server.tts, "synthesize",
                            _raise(RuntimeError("model hỏng")))

        server._run_tts(str(folder), "Xin chào.", "Ngọc Lan")

        state = server.meeting_tts_status(str(folder))
        assert state["state"] == "error" and "model hỏng" in state["error"]

    def test_audio_is_refused_for_a_folder_outside_the_base(self, meetings_dir):
        assert server.meeting_tts_audio("/etc").get("error")

    def test_audio_reports_that_nothing_has_been_read_yet(self, meetings_dir):
        folder = self._meeting(meetings_dir, "2026-08-10-0810")

        assert "chưa có" in server.meeting_tts_audio(str(folder))["error"]


class _Noop:
    def start(self):
        pass


def _no_thread(**kwargs):
    return _Noop()


def _raise(exc):
    def _boom(*args, **kwargs):
        raise exc
    return _boom
