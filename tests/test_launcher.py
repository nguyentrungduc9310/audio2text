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


class TestWindowCloseBehaviour:
    """Closing the window must not stop automatic capture.

    Tying the servers to the window meant capture only ran while someone kept a
    window open, which is the one thing the feature exists to remove.
    """

    def test_the_window_only_hides_once_the_menu_bar_is_up(self, launcher):
        launcher._menu_bar["installed"] = True
        try:
            assert launcher.should_hide_on_close() is True
        finally:
            launcher._menu_bar["installed"] = False

    def test_without_a_menu_bar_the_window_closes_for_real(self, launcher):
        # A hidden window with no menu bar and no Dock icon would strand the
        # app: no way to reach it, no way to quit it.
        launcher._menu_bar["installed"] = False

        assert launcher.should_hide_on_close() is False

    def test_the_claude_cli_directory_is_on_the_child_path(self, launcher):
        # Launched from Finder the PATH is /usr/bin:/bin:/usr/sbin:/sbin, and the
        # summariser lives in ~/.local/bin.
        env = launcher._with_tool_path({"PATH": "/usr/bin:/bin"})

        assert os.path.expanduser("~/.local/bin") in env["PATH"]
