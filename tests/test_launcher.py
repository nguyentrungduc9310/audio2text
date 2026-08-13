import importlib.util
import inspect
import os
import types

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


class TestExternalMenuBar:
    """a2t-menubar owns the menu bar, and needs two things from this process.

    It is a compiled binary inside the bundle because that is the only kind of
    process macOS will draw a status item for here. So it has to be told the API
    port, which is picked at random, and it has to be able to move a window it
    does not own.
    """

    def test_the_flag_is_what_marks_an_external_menu_bar(self, launcher):
        assert launcher.has_external_menu_bar(["--external-menu-bar"]) is True
        assert launcher.has_external_menu_bar(["--background"]) is False

    def test_an_external_menu_bar_is_enough_to_hide_on_close(self, launcher, monkeypatch):
        monkeypatch.setitem(launcher._menu_bar, "installed", False)
        monkeypatch.setitem(launcher._menu_bar, "external", True)

        assert launcher.should_hide_on_close() is True

    def test_the_session_carries_what_the_menu_bar_cannot_guess(self, launcher):
        document = launcher.session_document(8000, 8501, 51234, "secret")

        assert document["api_url"] == "http://127.0.0.1:8000"
        assert document["ui_url"] == "http://127.0.0.1:8501"
        assert document["control_port"] == 51234
        assert document["control_token"] == "secret"

    def test_the_session_file_is_private_and_goes_away(self, launcher, monkeypatch, tmp_path):
        # It holds the control token, and any other account on the machine can
        # reach a loopback port — so the mode is what stops somebody else ending
        # a recording halfway through.
        monkeypatch.setattr(launcher, "STATE_DIR", str(tmp_path / "state"))

        launcher.write_session({"api_url": "http://127.0.0.1:1"})
        path = launcher.session_path()

        assert os.path.exists(path)
        assert oct(os.stat(path).st_mode)[-3:] == "600"

        launcher.clear_session()

        assert not os.path.exists(path)

    def test_clearing_a_session_that_is_not_there_is_not_an_error(self, launcher, monkeypatch,
                                                                 tmp_path):
        monkeypatch.setattr(launcher, "STATE_DIR", str(tmp_path))

        launcher.clear_session()

    def test_a_command_needs_the_token(self, launcher):
        assert launcher.parse_control_line("tok show", "tok") == "show"
        assert launcher.parse_control_line("wrong show", "tok") == ""
        assert launcher.parse_control_line("show", "tok") == ""
        assert launcher.parse_control_line("", "tok") == ""

    def test_the_command_is_taken_as_written_but_not_as_typed(self, launcher):
        assert launcher.parse_control_line("tok  SHOW \n", "tok") == "show"

    def test_show_and_hide_reach_the_window(self, launcher, monkeypatch):
        # _on_main_thread queues onto a run loop that pytest never runs.
        monkeypatch.setattr(launcher, "_on_main_thread", lambda work: work())
        calls = []
        handle = types.SimpleNamespace(show=lambda: calls.append("show"),
                                       hide=lambda: calls.append("hide"))

        assert launcher.control_reply("show", handle) == "ok"
        assert launcher.control_reply("hide", handle) == "ok"
        assert calls == ["show", "hide"]

    def test_an_unproven_command_is_refused_rather_than_obeyed(self, launcher):
        assert launcher.control_reply("", None) == "unauthorised"

    def test_an_unknown_command_says_so(self, launcher):
        assert "explode" in launcher.control_reply("explode", None)

    def test_quit_is_acknowledged_before_anything_is_stopped(self, launcher):
        # The reply has to go out first; the socket dies with the process.
        assert launcher.control_reply("quit", None) == "ok"


class TestMenuBarIsActuallyDrawn:
    """An item macOS accepted is not necessarily an item macOS draws.

    Measured on this bundle: install() succeeds, isVisible() answers true, an
    NSStatusBarWindow exists — and nothing appears in the menu bar, because the
    process image is Apple's Python.app while LaunchServices registered
    Audio2Text.app. The same code from a terminal, where the two agree, shows up
    at once. So the count of what is on screen is the only usable answer, and
    hide-on-close depends on getting it right: hiding the window on the strength
    of an icon that was never drawn strands the app with no way back.
    """

    def test_an_item_that_appeared_counts_as_drawn(self, launcher):
        assert launcher.menu_bar_is_drawn(12, 13) is True

    def test_an_item_that_never_appeared_does_not(self, launcher):
        assert launcher.menu_bar_is_drawn(12, 12) is False

    def test_a_check_that_could_not_run_does_not_disable_the_menu_bar(self, launcher):
        # Without Quartz there is no way to look. Refusing the menu bar then
        # would break the case that works on the strength of a missing import.
        assert launcher.menu_bar_is_drawn(None, None) is True
        assert launcher.menu_bar_is_drawn(12, None) is True
        assert launcher.menu_bar_is_drawn(None, 13) is True

    def test_the_menu_bar_layer_is_the_one_status_items_use(self, launcher):
        assert launcher.MENU_BAR_LAYER == 25

    def test_counting_the_real_menu_bar_returns_something_sane(self, launcher):
        count = launcher.menu_bar_item_count()

        # None on a machine without Quartz; otherwise a clock and a few others.
        assert count is None or count >= 0


class TestOwnOutput:
    """Whatever the launcher prints has to land somewhere it can be read.

    A deleted method left a call behind in the menu bar's refresh, so install()
    raised every time and the app printed "menu bar unavailable" to a stderr that
    the bundle connects to nothing. Ten days passed with the status item simply
    absent and no trace of why.
    """

    class _Tty:
        def isatty(self):
            return True

    class _NotATty:
        def isatty(self):
            return False

    class _Closed:
        def isatty(self):
            raise ValueError("I/O operation on closed file")

    def test_a_terminal_is_left_alone(self, launcher):
        assert launcher.should_capture_output(self._Tty()) is False

    def test_a_launch_with_no_terminal_is_captured(self, launcher):
        assert launcher.should_capture_output(self._NotATty()) is True

    def test_a_stream_that_cannot_answer_is_captured(self, launcher):
        assert launcher.should_capture_output(self._Closed()) is True

    def test_the_log_sits_with_the_others(self, launcher):
        assert launcher.LOG_DIR.endswith(os.path.join("Library", "Logs", "Audio2Text"))


class TestBackgroundLaunch:
    """A login launch gets no window; a launch by hand gets one.

    Automatic capture is worthless if it only runs while somebody keeps a window
    open, and a window opening by itself at every boot is worse than the problem
    it solves. The two cases are told apart by the flag the login item passes.
    """

    def test_a_login_launch_opens_no_window(self, launcher):
        assert launcher.should_show_window_at_start(["--background"]) is False

    def test_a_launch_by_hand_opens_a_window(self, launcher):
        # Nothing on screen after double-clicking an app reads as a failure to
        # start, whatever the menu bar says.
        assert launcher.should_show_window_at_start([]) is True

    def test_other_arguments_do_not_suppress_the_window(self, launcher):
        assert launcher.should_show_window_at_start(["-psn_0_12345"]) is True

    def test_the_flag_survives_the_rosetta_re_exec(self, launcher):
        # The re-exec used to rebuild the command without argv, which would have
        # turned every login launch into an ordinary one.
        command = launcher._native_arch_command("/py", "/l.py", ["--background"])

        assert command == ["arch", "-arm64", "/py", "/l.py", "--background"]


class TestWindowCloseBehaviour:
    """Closing the window hides it, but only when the menu bar is there.

    Hiding it without one would leave a running app with no window, no Dock icon
    and no way to quit — and install() has already failed silently for ten days
    once, so that branch is not hypothetical.
    """

    def test_the_close_is_intercepted_once_the_menu_bar_is_up(self, launcher, monkeypatch):
        monkeypatch.setitem(launcher._menu_bar, "installed", True)

        assert launcher.should_hide_on_close() is True

    def test_without_a_menu_bar_the_close_is_left_alone(self, launcher, monkeypatch):
        monkeypatch.setitem(launcher._menu_bar, "installed", False)

        assert launcher.should_hide_on_close() is False

    def test_the_notice_is_shown_once_and_then_never_again(self, launcher, monkeypatch, tmp_path):
        # The window vanishing with nothing said about where it went is what got
        # this reported as a bug twice. Saying it every time would be its own bug.
        flag = tmp_path / ".audio2text" / "window-close-notice-seen"
        monkeypatch.setattr(launcher, "close_notice_path", lambda: str(flag))

        assert launcher.close_notice_needed() is True

        launcher.remember_close_notice()

        assert launcher.close_notice_needed() is False

    def test_an_unwritable_state_directory_does_not_raise(self, launcher, monkeypatch):
        monkeypatch.setattr(launcher, "close_notice_path", lambda: "/dev/null/nope/flag")

        launcher.remember_close_notice()

        assert launcher.close_notice_needed() is True

    def test_exiting_stops_the_servers(self, launcher):
        # The window close path just returns from main(), so the children are
        # only cleaned up because shutdown() is registered with atexit.
        source = inspect.getsource(launcher)

        assert "atexit.register(shutdown)" in source

    def test_the_claude_cli_directory_is_on_the_child_path(self, launcher):
        # Launched from Finder the PATH is /usr/bin:/bin:/usr/sbin:/sbin, and the
        # summariser lives in ~/.local/bin.
        env = launcher._with_tool_path({"PATH": "/usr/bin:/bin"})

        assert os.path.expanduser("~/.local/bin") in env["PATH"]
