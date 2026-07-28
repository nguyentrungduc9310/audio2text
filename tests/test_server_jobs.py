import pytest

import server
from core.queue_manager import JobStatus


@pytest.fixture
def job_id():
    return server.queue.create_job("meeting.m4a", "large-v3-turbo")


class TestFailureReporting:
    """A failed job has to explain itself; the UI polls /batch/status."""

    def test_status_includes_the_error_message(self, job_id):
        server.queue.update_status(
            job_id, JobStatus.FAILED,
            error="FileNotFoundError: [Errno 2] No such file or directory: 'ffmpeg'",
        )

        status = server.batch_status(job_id)

        assert "ffmpeg" in status["error"]

    def test_status_carries_no_error_while_healthy(self, job_id):
        server.queue.update_status(job_id, JobStatus.PROCESSING, progress=40)

        assert server.batch_status(job_id)["error"] is None

    def test_a_raised_exception_reaches_the_job(self, job_id, monkeypatch):
        def explode(*args, **kwargs):
            raise FileNotFoundError(2, "No such file or directory", "ffmpeg")

        monkeypatch.setattr(server.transcriber, "transcribe", explode)

        server._process_job(job_id, "/nonexistent/in", "/nonexistent/in",
                            "large-v3-turbo", True)

        job = server.queue.get_job(job_id)

        assert job["status"] == JobStatus.FAILED
        assert "FileNotFoundError" in job["error"]
        assert "ffmpeg" in job["error"]

    def test_an_exception_with_no_message_still_names_its_type(self, job_id, monkeypatch):
        class TranscriptionAborted(Exception):
            pass

        def explode(*args, **kwargs):
            raise TranscriptionAborted()

        monkeypatch.setattr(server.transcriber, "transcribe", explode)

        server._process_job(job_id, "/nonexistent/in", "/nonexistent/in",
                            "large-v3-turbo", True)

        assert server.queue.get_job(job_id)["error"] == "TranscriptionAborted"


class TestGlossaryParsing:

    def test_a_json_object_is_accepted(self):
        assert server._parse_glossary('{"キャンペーン": "chiến dịch"}') == {
            "キャンペーン": "chiến dịch"
        }

    def test_malformed_json_is_ignored_rather_than_fatal(self):
        assert server._parse_glossary("not json") is None

    def test_a_json_array_is_rejected(self):
        assert server._parse_glossary('["a", "b"]') is None

    def test_nothing_supplied_is_nothing_applied(self):
        assert server._parse_glossary(None) is None
        assert server._parse_glossary("") is None
