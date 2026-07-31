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

`--bare` looks like it would do all of this at once. It must not be used: it
forces authentication through ANTHROPIC_API_KEY and never reads the OAuth
credentials, which is exactly the bill this provider exists to avoid.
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

# Summarising needs no tools. Denying them keeps a stray instruction inside a
# transcript from turning into a file read.
DISALLOWED_TOOLS = (
    "Bash Edit Write Read Glob Grep WebFetch WebSearch Task "
    "NotebookEdit TodoWrite Skill"
)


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
) -> List[str]:
    """Assemble the argv for one non-interactive run.

    The user prompt is not here on purpose — it goes over stdin, because a long
    transcript would otherwise risk blowing past ARG_MAX.
    """
    cmd = [
        binary,
        "-p",
        "--output-format", "stream-json" if stream else "json",
        "--model", model,
        "--strict-mcp-config",
        "--no-session-persistence",
        "--setting-sources", "project",
        "--disallowed-tools", DISALLOWED_TOOLS,
    ]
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
    """Pull the reply and token count out of `--output-format json` output.

    Returns (text, output_tokens). Raises RuntimeError when the CLI reported a
    failure, since a failed summary must not be mistaken for an empty one.
    """
    stdout = stdout.strip()
    if not stdout:
        raise RuntimeError("claude returned no output")

    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        # A plain-text reply is still usable; only structured errors matter.
        return stdout, None

    if isinstance(payload, dict):
        if payload.get("is_error"):
            raise RuntimeError(payload.get("result") or "claude reported an error")
        usage = payload.get("usage") or {}
        return payload.get("result", ""), usage.get("output_tokens")

    return stdout, None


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
    ) -> LLMResponse:
        # temperature has no equivalent in the CLI; accepted for interface
        # compatibility and ignored rather than silently faked.
        binary = self.binary()
        if binary is None:
            raise RuntimeError("claude CLI is not installed or not on PATH")

        model_name = model or self.default_model
        stream = on_token is not None
        cmd = build_command(binary, model_name, system_prompt, stream)

        logger.info(
            "claude generate: model=%s, prompt_len=%d, stream=%s",
            model_name, len(prompt), stream,
        )

        if stream:
            text, tokens = self._run_streaming(cmd, prompt, on_token)
        else:
            text, tokens = self._run_blocking(cmd, prompt)

        return LLMResponse(
            text=text,
            model=model_name,
            provider="claude-cli",
            tokens_used=tokens,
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
            raise RuntimeError(f"claude exited {result.returncode}: {detail}")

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
            if event.get("type") == "result":
                if event.get("is_error"):
                    process.wait(timeout=10)
                    raise RuntimeError(event.get("result") or "claude reported an error")
                tokens = (event.get("usage") or {}).get("output_tokens")
                final = event.get("result") or final

        try:
            process.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            raise RuntimeError(f"claude timed out after {self.timeout}s")

        if process.returncode != 0:
            detail = (process.stderr.read() or "").strip()[:500]
            raise RuntimeError(f"claude exited {process.returncode}: {detail}")

        text = "".join(chunks)
        if not text and final:
            # No deltas arrived but the answer did. Hand it over whole rather
            # than returning nothing, and let the caller see it.
            on_token(final)
            text = final
        return text, tokens

    def list_models(self) -> List[str]:
        return ["sonnet", "opus", "haiku"]

    def provider_name(self) -> str:
        return "claude-cli"

    def context_window(self) -> int:
        return CONTEXT_WINDOW
