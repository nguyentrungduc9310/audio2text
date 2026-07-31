"""LLM provider backed by the Claude Code CLI.

Summarising a meeting through `claude -p` bills against the Claude subscription
that is already paid for, rather than a separate Anthropic API key. That is the
whole reason this provider exists: the local models are not good enough for
meeting minutes, and a second bill for the same capability is not worth paying.

Three flags do the heavy lifting, each for a measured reason:

  --setting-sources project   Run from a directory with no project settings and
                              user settings stay unloaded, so SessionStart hooks
                              never fire. With the hooks in place a trivial
                              summary took 27s and dragged ~27k tokens of
                              unrelated instructions into the context; without
                              them it takes ~3s.
  --system-prompt             Replaces Claude Code's agent system prompt instead
                              of appending to it, which drops cached input from
                              ~30k tokens to zero. The caller's prompt is all
                              the model sees.
  --strict-mcp-config         No MCP servers, so a summary cannot reach out to
                              anything.
  --tools ""                  No tools at all. `--disallowed-tools` only denies
                              their *use*; the schemas still ship with every
                              request. Measured: a 13-character prompt carried
                              11,536 tokens of tool definitions. With `--tools ""`
                              the same prompt carries none.

`--bare` looks like it would do all of this at once. It must not be used: it
forces authentication through ANTHROPIC_API_KEY and never reads the OAuth
credentials, which is exactly the bill this provider exists to avoid.

Sessions matter for asking questions about a meeting. Claude's prompt cache is
keyed on a prefix ending at a breakpoint, and the CLI puts that breakpoint after
the whole prompt — so appending a new question to the same transcript reuses
nothing. Measured over three follow-ups on a 16k-token transcript:

    resending the transcript   create=19,072  read=11,647   $0.14 a question
    --resume, question only    create=   710  read=17,116   $0.02 a question

The transcript stays in the session, cached, and only the question travels.
"""

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from typing import List, Optional

from core.llm_provider import LLMProvider, LLMResponse

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sonnet"
DEFAULT_TIMEOUT = 900

# Claude's window is 200k; leave room for the reply and the caller's framing.
CONTEXT_WINDOW = 180000

# Where the CLI hides when PATH is minimal, as it is under the .app bundle.
CANDIDATE_PATHS = (
    "~/.local/bin/claude",
    "/opt/homebrew/bin/claude",
    "/usr/local/bin/claude",
)

# What the CLI says when the session we asked to resume is gone.
NO_SESSION_MARKER = "No conversation found with session ID"


class SessionExpired(RuntimeError):
    """A resumed session no longer exists, so the caller must start over.

    Distinct from a generic failure because recovering means rebuilding the
    prompt the session was holding — something only the caller can do.
    """


def find_binary() -> Optional[str]:
    """Locate the claude CLI, tolerating a stripped-down PATH."""
    found = shutil.which("claude")
    if found:
        return found
    for candidate in CANDIDATE_PATHS:
        path = os.path.expanduser(candidate)
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def build_command(
    binary: str,
    model: str,
    system_prompt: str,
    stream: bool,
    session_id: Optional[str] = None,
    keep_session: bool = False,
) -> List[str]:
    """Assemble the argv for one non-interactive run.

    The user prompt is not here on purpose — it goes over stdin, because a long
    transcript would otherwise risk blowing past ARG_MAX.

    A one-shot call throws its session away; that is the default, since a
    summary is never followed up on. Pass `keep_session` to keep the first turn
    of a conversation, then `session_id` to continue it.
    """
    cmd = [
        binary,
        "-p",
        "--output-format", "stream-json" if stream else "json",
        "--model", model,
        "--strict-mcp-config",
        "--setting-sources", "project",
        "--tools", "",
    ]
    if session_id:
        cmd += ["--resume", session_id]
    elif not keep_session:
        cmd += ["--no-session-persistence"]
    if stream:
        # Without --include-partial-messages the CLI emits no stream_event lines
        # at all: just the finished assistant message and a result. Streaming
        # then silently produced an empty answer.
        cmd += ["--verbose", "--include-partial-messages"]
    if system_prompt:
        cmd += ["--system-prompt", system_prompt]
    return cmd


def build_env() -> dict:
    """Environment for the child process.

    ANTHROPIC_API_KEY is removed deliberately. If it is set, the CLI would
    authenticate with it and charge the API account — the exact cost this
    provider exists to avoid. Callers who want API billing have APIProvider.
    """
    env = dict(os.environ)
    for key in ("ANTHROPIC_API_KEY", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"):
        env.pop(key, None)
    return env


def extract_text(stdout: str) -> tuple:
    """Pull the reply out of `--output-format json` output.

    Returns (text, output_tokens, session_id). Raises RuntimeError when the CLI
    reported a failure, since a failed summary must not be mistaken for an empty
    one.
    """
    stdout = stdout.strip()
    if not stdout:
        raise RuntimeError("claude returned no output")

    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        # A plain-text reply is still usable; only structured errors matter.
        return stdout, None, None

    if isinstance(payload, dict):
        if payload.get("is_error"):
            raise RuntimeError(payload.get("result") or "claude reported an error")
        usage = payload.get("usage") or {}
        return (
            payload.get("result", ""),
            usage.get("output_tokens"),
            payload.get("session_id"),
        )

    return stdout, None, None


def result_error_detail(event: dict) -> str:
    """Why a `result` event failed.

    Streaming and blocking report a dead session differently: blocking puts the
    reason in `result`, streaming leaves that empty and lists it under `errors`.
    Reading only the first turned an expired session into an unrecoverable
    "claude reported an error".
    """
    errors = event.get("errors") or []
    parts = [str(part) for part in errors if part]
    detail = event.get("result")
    if detail:
        parts.insert(0, str(detail))
    return "; ".join(parts) or "claude reported an error"


def _failure(detail: str) -> RuntimeError:
    """The right exception for a CLI failure, so recoverable ones stay so."""
    if NO_SESSION_MARKER in detail:
        return SessionExpired(detail)
    return RuntimeError(detail)


def iter_stream_text(line: str) -> Optional[str]:
    """Return the text delta carried by one stream-json line, if any."""
    line = line.strip()
    if not line:
        return None
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return None
    if event.get("type") != "stream_event":
        return None
    inner = event.get("event") or {}
    if inner.get("type") != "content_block_delta":
        return None
    delta = inner.get("delta") or {}
    if delta.get("type") != "text_delta":
        return None
    return delta.get("text")


class ClaudeCLIProvider(LLMProvider):

    def __init__(self, default_model: str = DEFAULT_MODEL, timeout: int = DEFAULT_TIMEOUT):
        self.default_model = default_model
        self.timeout = timeout
        self._binary: Optional[str] = None
        self._availability_cache: Optional[bool] = None
        self._availability_cache_time: float = 0.0
        self._workdir: Optional[str] = None

    def binary(self) -> Optional[str]:
        if self._binary is None:
            self._binary = find_binary()
        return self._binary

    def workdir(self) -> str:
        """A directory with no project settings, so no hooks load.

        Reusing one directory keeps the CLI's own caches warm between calls.
        """
        if self._workdir is None or not os.path.isdir(self._workdir):
            self._workdir = tempfile.mkdtemp(prefix="a2t-claude-")
        return self._workdir

    def is_available(self) -> bool:
        now = time.monotonic()
        if self._availability_cache is not None and (now - self._availability_cache_time) < 30:
            return self._availability_cache

        available = self.binary() is not None
        self._availability_cache = available
        self._availability_cache_time = now
        if not available:
            logger.info("claude CLI not found on PATH")
        return available

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        model: Optional[str] = None,
        temperature: float = 0.3,
        on_token=None,
        session_id: Optional[str] = None,
        keep_session: bool = False,
    ) -> LLMResponse:
        # temperature has no equivalent in the CLI; accepted for interface
        # compatibility and ignored rather than silently faked.
        binary = self.binary()
        if binary is None:
            raise RuntimeError("claude CLI is not installed or not on PATH")

        model_name = model or self.default_model
        stream = on_token is not None
        cmd = build_command(
            binary, model_name, system_prompt, stream,
            session_id=session_id, keep_session=keep_session,
        )

        logger.info(
            "claude generate: model=%s, prompt_len=%d, stream=%s, resume=%s",
            model_name, len(prompt), stream, bool(session_id),
        )

        if stream:
            text, tokens, sid = self._run_streaming(cmd, prompt, on_token)
        else:
            text, tokens, sid = self._run_blocking(cmd, prompt)

        return LLMResponse(
            text=text,
            model=model_name,
            provider="claude-cli",
            tokens_used=tokens,
            session_id=sid or session_id,
        )

    def _run_blocking(self, cmd: List[str], prompt: str) -> tuple:
        try:
            result = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd=self.workdir(),
                env=build_env(),
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"claude timed out after {self.timeout}s")

        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()[:500]
            raise _failure(detail or f"claude exited {result.returncode}")

        return extract_text(result.stdout)

    def _run_streaming(self, cmd: List[str], prompt: str, on_token) -> tuple:
        process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=self.workdir(),
            env=build_env(),
        )

        try:
            process.stdin.write(prompt)
            process.stdin.close()
        except BrokenPipeError:
            pass

        chunks = []
        tokens = None
        final = None
        sid = None
        for line in process.stdout:
            piece = iter_stream_text(line)
            if piece:
                chunks.append(piece)
                on_token(piece)
                continue
            # The terminal result line carries the token count, and the whole
            # answer — which is what saves us if the deltas never arrive.
            try:
                event = json.loads(line.strip() or "{}")
            except json.JSONDecodeError:
                continue
            sid = event.get("session_id") or sid
            if event.get("type") == "result":
                if event.get("is_error"):
                    process.wait(timeout=10)
                    raise _failure(result_error_detail(event))
                tokens = (event.get("usage") or {}).get("output_tokens")
                final = event.get("result") or final

        try:
            process.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            raise RuntimeError(f"claude timed out after {self.timeout}s")

        if process.returncode != 0:
            detail = (process.stderr.read() or "").strip()[:500]
            raise _failure(detail or f"claude exited {process.returncode}")

        text = "".join(chunks)
        if not text and final:
            # No deltas arrived but the answer did. Hand it over whole rather
            # than returning nothing, and let the caller see it.
            on_token(final)
            text = final
        return text, tokens, sid

    def list_models(self) -> List[str]:
        return ["sonnet", "opus", "haiku"]

    def provider_name(self) -> str:
        return "claude-cli"

    def context_window(self) -> int:
        return CONTEXT_WINDOW
