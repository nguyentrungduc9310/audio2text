import json
import os

import pytest

from core.claude_cli_provider import (
    ClaudeCLIProvider,
    build_command,
    build_env,
    extract_text,
    iter_stream_text,
)


class TestCommandConstruction:

    def test_hooks_are_kept_out_by_not_loading_user_settings(self):
        # SessionStart hooks turned a 3s summary into 27s and injected ~27k
        # tokens of unrelated instructions. They live in user settings.
        cmd = build_command("/bin/claude", "sonnet", "be terse", stream=False)

        assert "--setting-sources" in cmd
        assert cmd[cmd.index("--setting-sources") + 1] == "project"

    def test_bare_is_never_passed(self):
        # --bare would silence the hooks too, but it forces ANTHROPIC_API_KEY
        # auth and ignores the OAuth credentials, so it bills the API account.
        cmd = build_command("/bin/claude", "sonnet", "be terse", stream=False)

        assert "--bare" not in cmd

    def test_system_prompt_replaces_rather_than_appends(self):
        # Replacing drops cached input from ~30k tokens to zero.
        cmd = build_command("/bin/claude", "sonnet", "be terse", stream=False)

        assert "--system-prompt" in cmd
        assert "--append-system-prompt" not in cmd
        assert cmd[cmd.index("--system-prompt") + 1] == "be terse"

    def test_an_empty_system_prompt_is_omitted(self):
        cmd = build_command("/bin/claude", "sonnet", "", stream=False)

        assert "--system-prompt" not in cmd

    def test_tools_are_denied(self):
        cmd = build_command("/bin/claude", "sonnet", "s", stream=False)

        denied = cmd[cmd.index("--disallowed-tools") + 1]
        for tool in ("Bash", "Read", "Write", "WebFetch"):
            assert tool in denied

    def test_the_prompt_is_not_an_argument(self):
        # A two-hour transcript passed as argv would risk ARG_MAX; it goes on
        # stdin instead.
        cmd = build_command("/bin/claude", "sonnet", "sys", stream=False)

        assert not any("transcript" in part.lower() for part in cmd)
        assert cmd[1] == "-p"
        assert cmd[2] == "--output-format"

    def test_streaming_switches_the_output_format(self):
        cmd = build_command("/bin/claude", "sonnet", "s", stream=True)

        assert cmd[cmd.index("--output-format") + 1] == "stream-json"
        assert "--verbose" in cmd

    def test_blocking_uses_single_shot_json(self):
        cmd = build_command("/bin/claude", "sonnet", "s", stream=False)

        assert cmd[cmd.index("--output-format") + 1] == "json"
        assert "--verbose" not in cmd

    def test_model_is_passed_through(self):
        cmd = build_command("/bin/claude", "opus", "s", stream=False)

        assert cmd[cmd.index("--model") + 1] == "opus"


class TestEnvironment:

    def test_an_api_key_in_the_environment_is_dropped(self, monkeypatch):
        # Leaving it set would authenticate against the API account and bill
        # per token — the cost this provider exists to avoid.
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-be-used")

        assert "ANTHROPIC_API_KEY" not in build_env()

    def test_the_rest_of_the_environment_survives(self, monkeypatch):
        monkeypatch.setenv("A2T_MARKER", "kept")

        assert build_env().get("A2T_MARKER") == "kept"

    def test_nested_invocation_markers_are_cleared(self, monkeypatch):
        monkeypatch.setenv("CLAUDECODE", "1")

        assert "CLAUDECODE" not in build_env()


class TestResultParsing:

    def test_the_reply_is_read_out_of_the_json_envelope(self):
        payload = json.dumps({
            "result": "Ba quyết định chính...",
            "is_error": False,
            "usage": {"output_tokens": 53},
        })

        text, tokens = extract_text(payload)

        assert text == "Ba quyết định chính..."
        assert tokens == 53

    def test_a_reported_error_raises_instead_of_returning_empty(self):
        # A failed summary that returns "" would be written to disk as if the
        # meeting had no content.
        payload = json.dumps({"is_error": True, "result": "rate limit reached"})

        with pytest.raises(RuntimeError, match="rate limit"):
            extract_text(payload)

    def test_empty_output_raises(self):
        with pytest.raises(RuntimeError, match="no output"):
            extract_text("   ")

    def test_plain_text_output_is_accepted(self):
        text, tokens = extract_text("just a summary")

        assert text == "just a summary"
        assert tokens is None


class TestStreamParsing:

    def _delta(self, text):
        return json.dumps({
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": text},
            },
        })

    def test_a_text_delta_is_extracted(self):
        assert iter_stream_text(self._delta("Đức")) == "Đức"

    def test_reassembling_deltas_reproduces_the_reply(self):
        pieces = ["Đ", "ức báo ASR", " đã xong."]
        joined = "".join(iter_stream_text(self._delta(p)) for p in pieces)

        assert joined == "Đức báo ASR đã xong."

    def test_non_delta_events_are_ignored(self):
        assert iter_stream_text(json.dumps({"type": "system", "subtype": "init"})) is None

    def test_tool_use_deltas_are_ignored(self):
        line = json.dumps({
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "delta": {"type": "input_json_delta", "partial_json": "{"},
            },
        })

        assert iter_stream_text(line) is None

    def test_malformed_lines_do_not_crash_the_stream(self):
        assert iter_stream_text("not json at all") is None
        assert iter_stream_text("") is None


class TestProvider:

    def test_it_reports_unavailable_when_the_binary_is_missing(self, monkeypatch):
        provider = ClaudeCLIProvider()
        monkeypatch.setattr(provider, "binary", lambda: None)
        provider._availability_cache = None

        assert provider.is_available() is False

    def test_generating_without_the_binary_raises_a_clear_error(self, monkeypatch):
        provider = ClaudeCLIProvider()
        monkeypatch.setattr(provider, "binary", lambda: None)

        with pytest.raises(RuntimeError, match="not installed"):
            provider.generate("summarise this")

    def test_the_working_directory_has_no_project_settings(self):
        # The whole hook-suppression trick depends on this directory being bare.
        provider = ClaudeCLIProvider()
        workdir = provider.workdir()

        assert os.path.isdir(workdir)
        assert not os.path.exists(os.path.join(workdir, ".claude"))
        assert not os.path.exists(os.path.join(workdir, "CLAUDE.md"))

    def test_the_working_directory_is_reused_between_calls(self):
        provider = ClaudeCLIProvider()

        assert provider.workdir() == provider.workdir()

    def test_it_satisfies_the_provider_interface(self):
        provider = ClaudeCLIProvider()

        assert provider.provider_name() == "claude-cli"
        assert provider.context_window() > 100000
        assert "sonnet" in provider.list_models()


class TestStreamingCommand:
    """Streaming silently returned an empty answer: without
    --include-partial-messages the CLI emits no stream_event lines at all, only
    the finished assistant message and a result."""

    def test_partial_messages_are_requested_when_streaming(self):
        cmd = build_command("/bin/claude", "sonnet", "s", stream=True)

        assert "--include-partial-messages" in cmd

    def test_they_are_not_requested_otherwise(self):
        cmd = build_command("/bin/claude", "sonnet", "s", stream=False)

        assert "--include-partial-messages" not in cmd

    def test_the_result_line_carries_the_whole_answer_as_a_fallback(self):
        # This is what is used when no deltas arrive.
        line = json.dumps({"type": "result", "is_error": False,
                           "result": "Ba quyết định chính", "usage": {"output_tokens": 12}})
        event = json.loads(line)

        assert event["result"] == "Ba quyết định chính"
        assert iter_stream_text(line) is None
