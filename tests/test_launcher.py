import importlib.util
import os

import pytest

LAUNCHER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "desktop", "launcher.py",
)


@pytest.fixture(scope="module")
def launcher():
    spec = importlib.util.spec_from_file_location("audio2text_launcher", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestToolPath:
    """LaunchServices hands GUI apps a PATH without Homebrew, and Whisper shells
    out to `ffmpeg` by bare name — so every transcription failed when the app was
    opened from Finder while a terminal launch worked."""

    def test_homebrew_is_appended_to_a_minimal_path(self, launcher, monkeypatch):
        monkeypatch.setattr(launcher, "EXTRA_PATH", ("/usr/bin", "/bin"))

        env = launcher._with_tool_path({"PATH": "/usr/sbin"})

        assert env["PATH"].split(os.pathsep) == ["/usr/sbin", "/usr/bin", "/bin"]

    def test_directories_already_present_are_not_duplicated(self, launcher, monkeypatch):
        monkeypatch.setattr(launcher, "EXTRA_PATH", ("/usr/bin",))

        env = launcher._with_tool_path({"PATH": "/usr/bin:/bin"})

        assert env["PATH"].split(os.pathsep).count("/usr/bin") == 1

    def test_directories_that_do_not_exist_are_skipped(self, launcher, monkeypatch):
        monkeypatch.setattr(launcher, "EXTRA_PATH", ("/nonexistent/homebrew/bin",))

        env = launcher._with_tool_path({"PATH": "/usr/bin"})

        assert env["PATH"] == "/usr/bin"

    def test_an_empty_path_is_handled(self, launcher, monkeypatch):
        monkeypatch.setattr(launcher, "EXTRA_PATH", ("/usr/bin",))

        assert launcher._with_tool_path({"PATH": ""})["PATH"] == "/usr/bin"

    def test_a_missing_path_key_is_handled(self, launcher, monkeypatch):
        monkeypatch.setattr(launcher, "EXTRA_PATH", ("/usr/bin",))

        assert launcher._with_tool_path({})["PATH"] == "/usr/bin"

    def test_the_default_covers_both_homebrew_prefixes(self, launcher):
        # Apple Silicon installs to /opt/homebrew, Intel to /usr/local. Dropping
        # either one silently reintroduces the "ffmpeg not found" failure.
        assert "/opt/homebrew/bin" in launcher.EXTRA_PATH
        assert "/usr/local/bin" in launcher.EXTRA_PATH
