"""Desktop launcher: runs the API and UI as child processes behind a menu bar item.

Started by the Audio2Text.app bundle. Picks free ports so it never collides with
a `./start.sh` session or the Docker container, waits for both servers to answer,
then hands the UI to a WebKit window.

The app is the menu bar item; the window is a thing you open when you want it.
Started by the login item it shows no window at all, so a meeting the next
morning is recorded without anybody having to leave a window open overnight.

Closing the window hid it and left capture running once before, and that was
reported as a broken close button twice in two days — because the app had opened
*as a window*, so closing it could only mean quit. It no longer does: there is no
Dock icon, the window is absent until asked for, and the first close says once
where the app went. Quit lives in the menu bar, and nowhere else.
"""

import atexit
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(HERE)
PYTHON = os.path.join(PROJECT_DIR, "venv", "bin", "python")

# LaunchServices hands GUI apps a minimal PATH — /usr/bin:/bin:/usr/sbin:/sbin —
# with no Homebrew on it. Whisper shells out to `ffmpeg` by bare name to decode
# audio, so without these every transcription dies on FileNotFoundError while a
# terminal launch works fine. ~/.local/bin carries the Claude CLI, which is what
# summarises meetings.
EXTRA_PATH = (
    "/opt/homebrew/bin",
    "/usr/local/bin",
    os.path.join(os.path.expanduser("~"), ".local", "bin"),
)

STARTUP_TIMEOUT = 120

# Launched from Finder there is no terminal to print to, so the servers log here.
LOG_DIR = os.path.join(os.path.expanduser("~"), "Library", "Logs", "Audio2Text")

# Passed by the login item. Everything else — Finder, the Dock, `open` by hand —
# means a person asked for the app just now and should be given a window.
BACKGROUND_FLAG = "--background"

# Passed by a2t-menubar, the compiled binary the bundle now runs. It owns the
# status item because one created here is never drawn — see "The status item the
# system will not draw" in CLAUDE.md — so this process must not build a second
# one, and must instead take instructions about the window over a socket.
EXTERNAL_MENU_BAR_FLAG = "--external-menu-bar"

# Alongside context.md and glossary.json, which is where this app keeps state.
STATE_DIR = os.path.join(os.path.expanduser("~"), ".audio2text")

CLOSE_NOTICE = (
    "Cửa sổ đã đóng, nhưng Audio2Text vẫn chạy ở thanh menu — biểu tượng 🎙 "
    "cạnh đồng hồ — để còn tự ghi cuộc họp tiếp theo.\n\n"
    "Bấm vào biểu tượng đó để mở lại cửa sổ, hoặc chọn “Thoát Audio2Text” "
    "để tắt hẳn."
)

_children = []

# Whether the menu bar came up. Closing the window is only safe to intercept
# when there is something left to reopen it from. "installed" is one drawn by
# macOS here; "external" is one owned by a2t-menubar, the compiled binary the
# bundle runs, which is the only kind that gets drawn from a bundle launch.
_menu_bar = {"installed": False, "external": False, "controller": None}


def _log_file(name):
    os.makedirs(LOG_DIR, exist_ok=True)
    return open(os.path.join(LOG_DIR, f"{name}.log"), "w")


def _tail(name, lines=15):
    path = os.path.join(LOG_DIR, f"{name}.log")

    try:
        with open(path) as handle:
            return "".join(handle.readlines()[-lines:]).strip()
    except OSError:
        return ""


def _with_tool_path(env):
    """Put Homebrew back on PATH so child processes can find ffmpeg."""
    parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]

    for extra in EXTRA_PATH:
        if os.path.isdir(extra) and extra not in parts:
            parts.append(extra)

    env["PATH"] = os.pathsep.join(parts)

    return env


def should_show_window_at_start(argv):
    """Whether to open the window on launch, or start in the menu bar alone.

    The login item passes --background, so a machine that has just been switched
    on gets the app armed and out of the way. Anything else means somebody opened
    it by hand a second ago, and an app that then shows nothing at all is
    indistinguishable from one that failed to start.
    """
    return BACKGROUND_FLAG not in list(argv)


def has_external_menu_bar(argv):
    """Whether a2t-menubar is running this process and owning the menu bar."""
    return EXTERNAL_MENU_BAR_FLAG in list(argv)


def should_hide_on_close():
    """Whether closing the window should hide it and leave capture running.

    Only true while there is a menu bar to bring it back from — one drawn by
    macOS here, or one owned by a2t-menubar. Hiding without either would leave a
    running app with no window, no Dock icon and no way to quit it, and the menu
    bar has already failed silently for ten days once, so this is not
    hypothetical.
    """
    return bool(_menu_bar["installed"] or _menu_bar["external"])


def close_notice_path():
    return os.path.join(STATE_DIR, "window-close-notice-seen")


def close_notice_needed():
    """Whether the "still running" notice has yet to be shown on this machine."""
    return not os.path.exists(close_notice_path())


def remember_close_notice():
    """Record that the notice has been shown, so it is shown exactly once."""
    path = close_notice_path()

    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)

        with open(path, "w") as handle:
            handle.write("shown\n")
    except OSError:
        # A notice that cannot be remembered is better shown again than not shown.
        pass


def should_capture_output(stream):
    """Whether to send our own output to a log file rather than leave it alone.

    A terminal is left alone, so a developer running this by hand still sees what
    it prints. Launched from the bundle there is no terminal: stdout and stderr go
    nowhere, which is how "menu bar unavailable: ..." was printed into a void
    every three seconds for ten days while nobody could see it.
    """
    try:
        return not stream.isatty()
    except (AttributeError, ValueError):
        return True


def _capture_own_output():
    """Point our own stdout and stderr at a log file. Returns the path, or ""."""
    if not should_capture_output(sys.stderr):
        return ""

    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        path = os.path.join(LOG_DIR, "launcher.log")
        handle = open(path, "w")

        # dup2 rather than reassigning sys.stdout, so output from C extensions
        # and from anything AppKit prints lands in the same file.
        os.dup2(handle.fileno(), 1)
        os.dup2(handle.fileno(), 2)
        handle.close()

        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except (OSError, ValueError, AttributeError):
        return ""

    return path


def session_path():
    """Where the ports of a running launcher are published.

    a2t-menubar needs the API port to draw its menu, and the launcher picks that
    port at random so as never to collide with ./start.sh or the container. A file
    is the whole protocol: written once both servers answer, removed on the way
    out. The pids are in it so the menu bar can still clean up if this process is
    killed outright rather than asked to quit.
    """
    return os.path.join(STATE_DIR, "session.json")


def session_document(api_port, ui_port, control_port, token):
    return {
        "api_url": f"http://127.0.0.1:{api_port}",
        "ui_url": f"http://127.0.0.1:{ui_port}",
        "control_port": control_port,
        "control_token": token,
        "launcher_pid": os.getpid(),
        "child_pids": [process.pid for process in _children],
    }


def write_session(document):
    """Publish the session, readable only by this user.

    The control token is in it, and a loopback port is reachable by every other
    account on the machine — so the file mode is the thing that keeps somebody
    else from stopping a recording halfway through.
    """
    path = session_path()

    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)

        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)

        with os.fdopen(descriptor, "w") as handle:
            json.dump(document, handle)
    except OSError:
        traceback.print_exc()


def clear_session():
    try:
        os.remove(session_path())
    except OSError:
        pass


def parse_control_line(line, token):
    """The command in one line from a2t-menubar, or "" if it is not ours.

    The line is "<token> <command>". Every other account on this machine can
    reach a loopback port, and `quit` stops a recording halfway through, so an
    unproven command is not a command.
    """
    parts = (line or "").strip().split(None, 1)

    if len(parts) != 2 or not secrets.compare_digest(parts[0], token):
        return ""

    return parts[1].strip().lower()


def control_reply(command, handle):
    """Act on one command. Returns what to send back.

    Kept apart from the socket so it can be tested without one. Unknown commands
    are named in the reply rather than ignored, because the two halves of this app
    are built separately and can drift.
    """
    if command == "ping":
        return "ok"

    if command == "show":
        _on_main_thread(handle.show)
        return "ok"

    if command == "hide":
        _on_main_thread(handle.hide)
        return "ok"

    if command == "quit":
        # Answered before acting: the socket dies with the process.
        return "ok"

    if not command:
        return "unauthorised"

    return f"unknown command {command!r}"


def _serve_control(handle, token):
    """Listen for window commands from a2t-menubar. Returns the port, or 0.

    A socket rather than a signal: the main thread sits inside NSApp.run() and
    never executes Python bytecode, so a signal handler registered here is never
    reached. Verified — SIGTERM does not stop this process.
    """
    try:
        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
    except OSError:
        traceback.print_exc()
        return 0

    port = listener.getsockname()[1]

    def serve():
        while True:
            try:
                connection, _ = listener.accept()
            except OSError:
                return

            command = ""

            with connection:
                try:
                    line = connection.recv(256).decode("utf-8", "replace")
                    command = parse_control_line(line, token)
                    connection.sendall(f"{control_reply(command, handle)}\n".encode())
                except OSError:
                    continue

            if command == "quit":
                shutdown()
                os._exit(0)

    threading.Thread(target=serve, daemon=True, name="control").start()

    return port


def _watch_parent(handle, interval=5.0):
    """Show the window if a2t-menubar dies, so the app cannot be left stranded.

    Without its menu bar this process has no icon, and in background mode no
    window and no Dock icon either — a running app that cannot be reached or quit.
    A parent of 1 means the binary that spawned us is gone.
    """
    def check():
        if os.getppid() != 1:
            _delay(interval, check)
            return

        print("menu bar: a2t-menubar exited; showing the window", flush=True)
        _menu_bar["external"] = False
        handle.show()

    # webview.start() calls this on a worker thread, and a timer scheduled there
    # goes onto a run loop that never runs. The first one has to be placed from
    # the main thread; the rest are placed by the timer itself, which fires there.
    _on_main_thread(lambda: _delay(interval, check))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(args, env, name):
    log = _log_file(name)

    # A new session means one killpg takes down the server and anything it forked.
    process = subprocess.Popen(
        args,
        cwd=PROJECT_DIR,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    _children.append(process)
    return process


def shutdown():
    clear_session()

    for process in _children:
        if process.poll() is not None:
            continue

        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            continue

    deadline = time.time() + 5

    for process in _children:
        remaining = max(deadline - time.time(), 0)

        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass

    _children.clear()


def _wait_for(url, process, timeout=STARTUP_TIMEOUT):
    deadline = time.time() + timeout

    while time.time() < deadline:
        if process.poll() is not None:
            return False

        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status < 500:
                    return True
        except (urllib.error.URLError, OSError):
            pass

        time.sleep(0.4)

    return False


def _fail(message, detail=""):
    """Report a startup failure through a dialog rather than a silent exit."""
    if detail:
        message = f"{message}\n\n{detail}"

    message = message.replace("\\", "\\\\").replace('"', '\\"')

    subprocess.run([
        "osascript", "-e",
        f'display alert "Audio2Text could not start" message "{message}" as critical',
    ], check=False)

    shutdown()
    sys.exit(1)


def _native_arch_command(executable, script, argv):
    """The command that re-runs us natively, arguments and all.

    Carrying argv across matters: without it a login-item launch loses
    --background and pops a window open on every boot.
    """
    return ["arch", "-arm64", executable, script, *list(argv)]


def _ensure_native_arch():
    """Re-exec natively if LaunchServices started us under Rosetta.

    The bundle executable is a shell script, so LaunchServices cannot read a
    Mach-O header to pick an architecture and may fall back to x86_64. The system
    Python is universal and starts happily, but the venv's compiled wheels are
    arm64-only, so the first `import pydantic_core` dies on a dlopen mismatch.
    Info.plist asks for arm64; this is the backstop if that is ignored.
    """
    if sys.platform != "darwin" or os.environ.get("AUDIO2TEXT_NATIVE_ARCH"):
        return

    try:
        translated = subprocess.run(
            ["sysctl", "-n", "sysctl.proc_translated"],
            capture_output=True, text=True, timeout=2,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return

    if translated != "1":
        return

    env = dict(os.environ, AUDIO2TEXT_NATIVE_ARCH="1")
    script = os.path.abspath(__file__)

    try:
        os.execve(
            "/usr/bin/arch",
            _native_arch_command(sys.executable, script, sys.argv[1:]),
            env,
        )
    except OSError:
        _fail("Audio2Text was launched under Rosetta and could not switch to "
              "native arm64.")


def main():
    _ensure_native_arch()
    _capture_own_output()

    # The arguments decide whether a window opens, so they are the first thing
    # worth knowing when the app comes up looking wrong.
    print(f"launcher starting, argv={sys.argv[1:]}", flush=True)

    if not os.path.exists(PYTHON):
        _fail(f"No virtualenv at {PYTHON}. Run ./setup.sh in {PROJECT_DIR}.")

    api_port = _free_port()
    ui_port = _free_port()

    atexit.register(shutdown)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))

    env = _with_tool_path(dict(os.environ))
    env["API_URL"] = f"http://127.0.0.1:{api_port}"
    env["PYTHONUNBUFFERED"] = "1"
    # The menu bar posts notifications from inside the bundle, where they belong
    # to Audio2Text and can open the meeting folder when clicked. The server's
    # osascript fallback would post a second one owned by Script Editor.
    env["A2T_NO_NOTIFY"] = "1"

    if shutil.which("ffmpeg", path=env["PATH"]) is None:
        _fail("ffmpeg is not installed, or is somewhere Audio2Text cannot see.",
              "Install it with:  brew install ffmpeg")

    api = _spawn(
        [PYTHON, "-m", "uvicorn", "server:app",
         "--host", "127.0.0.1", "--port", str(api_port)],
        env,
        "api",
    )

    if not _wait_for(f"http://127.0.0.1:{api_port}/health", api):
        _fail("The transcription API did not start.", _tail("api"))

    ui = _spawn(
        [PYTHON, "-m", "streamlit", "run", "app.py",
         "--server.port", str(ui_port),
         "--server.address", "127.0.0.1",
         "--server.headless", "true",
         "--server.maxUploadSize", "5120",
         "--browser.gatherUsageStats", "false"],
        env,
        "ui",
    )

    if not _wait_for(f"http://127.0.0.1:{ui_port}", ui):
        _fail("The user interface did not start.", _tail("ui"))

    import webview

    # WKWebView refuses downloads unless asked, and pywebview defaults to off.
    # A "Tải về" button then fell through to ordinary navigation: the webview
    # displayed the file instead of saving it, and without a declared charset
    # WebKit guessed the encoding and mangled every Vietnamese accent.
    webview.settings["ALLOW_DOWNLOADS"] = True

    showing_window = should_show_window_at_start(sys.argv[1:])

    # Hidden for a login-item launch. cocoa.first_show() skips ordering the
    # window front when hidden but still runs the event loop, so the menu bar
    # comes up either way.
    window = webview.create_window(
        "Audio2Text",
        f"http://127.0.0.1:{ui_port}",
        width=1440,
        height=960,
        min_size=(1024, 700),
        hidden=not showing_window,
    )

    handle = _WindowHandle(window)

    # Hide on close rather than quit, so capture outlives tidying your screen.
    # Returning True cancels the close; see BrowserView.should_close.
    #
    # This was removed once for good reason — a window that refuses to close
    # reads as broken — and comes back only with the two things that were
    # missing then: the Dock icon goes with the window, so the menu bar is
    # visibly the whole app, and a notice the first time says where the window
    # went. Without a menu bar to reopen it from, the close is left alone.
    def _hide_instead_of_closing():
        if not should_hide_on_close():
            return False

        handle.hide()

        if close_notice_needed():
            # Recorded first: a notice that fails to draw must not become a
            # notice that appears every single time.
            remember_close_notice()
            _on_main_thread(_show_close_notice)

        return True

    window.events.closing += _hide_instead_of_closing

    _adopt_bundle_identity()

    if has_external_menu_bar(sys.argv[1:]):
        # a2t-menubar owns the menu bar and needs two things: somewhere to read
        # the API port, and a way to ask for the window. It has no icon of ours
        # to fight over, so no status item is built here at all.
        _menu_bar["external"] = True
        token = secrets.token_hex(16)
        control_port = _serve_control(handle, token)
        write_session(session_document(api_port, ui_port, control_port, token))
        print(f"external menu bar: control port {control_port}", flush=True)

        webview.start(_watch_parent, (handle,), private_mode=False)
        return

    webview.start(_start_menu_bar, (api_port, handle, showing_window),
                  private_mode=False)


def _on_main_thread(work):
    """Run work on the main thread, which is the only place AppKit may be used.

    webview.start() hands its callback to a worker thread, and NSStatusBar is
    main-thread only: an item built anywhere else silently produces no icon at
    all — no error, just nothing — which is exactly what happened the first time.
    NSAlert is the same.
    """
    try:
        from Foundation import NSOperationQueue
    except ImportError:
        work()
        return

    # Wrapped rather than passed: these blocks are declared void, and PyObjC
    # raises "did not return None, expecting void return value" if the Python
    # side hands anything back. Callers should not have to think about it.
    def run():
        work()

    NSOperationQueue.mainQueue().addOperationWithBlock_(run)


# Status items live in the menu bar window layer. Counting what is on screen
# there is the only way to know whether one of ours is actually being drawn.
MENU_BAR_LAYER = 25

# How long to give macOS to draw the item before deciding it never will.
MENU_BAR_GRACE = 2.0


def menu_bar_item_count():
    """How many items are drawn in the menu bar right now, or None if unknown.

    NSStatusItem reports isVisible() true and hands back an NSStatusBarWindow
    even when macOS has quietly declined to draw it, so the object cannot be
    asked. Measured: this bundle's items are never drawn, because the process
    image is Apple's Python.app rather than anything inside Audio2Text.app —
    LaunchServices registered one app and the item is attributed to another. The
    same code run straight from a terminal, where the two agree, appears at once.
    """
    try:
        from Quartz import (
            CGWindowListCopyWindowInfo, kCGNullWindowID,
            kCGWindowListExcludeDesktopElements, kCGWindowListOptionOnScreenOnly,
        )
    except ImportError:
        return None

    try:
        windows = CGWindowListCopyWindowInfo(
            kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
            kCGNullWindowID,
        ) or []
    except Exception:
        return None

    return len([w for w in windows if w.get("kCGWindowLayer") == MENU_BAR_LAYER])


def menu_bar_is_drawn(before, after):
    """Whether an item appeared, given the counts either side of creating one.

    An unknown count means the check could not run, and a check that cannot run
    must not be the thing that disables the menu bar.
    """
    if before is None or after is None:
        return True

    return after > before


def _delay(seconds, work):
    """Run work later on the main thread. Returns False if it could not schedule.

    Must be called from the main thread: a timer scheduled anywhere else lands on
    a run loop that never runs, and never fires.
    """
    try:
        from Foundation import NSTimer
    except ImportError:
        return False

    # The block is void, so the return value of work() is dropped here rather
    # than raising out of PyObjC — see _on_main_thread.
    def fire(_timer):
        work()

    NSTimer.scheduledTimerWithTimeInterval_repeats_block_(seconds, False, fire)

    return True


def _set_activation_policy(accessory):
    """Take the Dock icon away, or give it back.

    Accessory has no Dock icon *and no menu bar*, which is right for an app
    sitting in the menu bar with nothing on screen — but the menu bar is where
    the Edit menu lives, and the Edit menu is what carries Cmd+C into the web
    view. So the policy follows the window rather than being set once.
    """
    try:
        from AppKit import (
            NSApplication, NSApplicationActivationPolicyAccessory,
            NSApplicationActivationPolicyRegular,
        )
    except ImportError:
        return

    NSApplication.sharedApplication().setActivationPolicy_(
        NSApplicationActivationPolicyAccessory if accessory
        else NSApplicationActivationPolicyRegular
    )


class _WindowHandle:
    """What the menu bar is handed instead of the window itself.

    menubar.install() only ever calls show() on it, so wrapping the window is
    enough to keep the Dock icon in step with whether anything is on screen.
    """

    def __init__(self, window):
        self._window = window

    def show(self):
        _set_activation_policy(accessory=False)
        self._window.show()

    def hide(self):
        self._window.hide()
        _set_activation_policy(accessory=True)


def _show_close_notice():
    """Say, once, that the app is still in the menu bar after the window closes.

    Hiding the window silently is what made the close button read as broken. One
    sentence, one time, is the difference between an app running in the
    background and an app ignoring you.
    """
    try:
        from AppKit import NSAlert, NSApplication, NSImage
    except ImportError:
        return

    # The window has just been hidden and the Dock icon has gone with it, so
    # without this the one notice the app ever shows can open behind something.
    NSApplication.sharedApplication().activateIgnoringOtherApps_(True)

    alert = NSAlert.alloc().init()
    alert.setMessageText_("Audio2Text vẫn đang chạy")
    alert.setInformativeText_(CLOSE_NOTICE)
    alert.addButtonWithTitle_("Đã hiểu")

    icon = os.path.join(HERE, "Audio2Text.icns")

    if os.path.exists(icon):
        image = NSImage.alloc().initWithContentsOfFile_(icon)

        if image is not None:
            alert.setIcon_(image)

    alert.runModal()


def _start_menu_bar(api_port, handle, showing_window):
    """Put the app in the menu bar once the GUI loop is running.

    Without a menu bar there is no way to reach or quit an app whose window is
    hidden, so a failure here has to end with something on screen. It must also
    stay contained — an early version raised inside AppKit and took the whole app
    down with it.
    """
    def quit_app():
        shutdown()
        os._exit(0)

    def fall_back_to_the_window():
        """The window is the only handle left, so put it on screen regardless.

        A running app with no menu bar, no window and no Dock icon cannot be
        reached or even quit, which is a worse outcome than a window nobody
        asked for.
        """
        _menu_bar["installed"] = False

        try:
            handle.show()
        except Exception:
            traceback.print_exc()

    def confirm_drawn(before, menubar_module):
        """Check that the item macOS accepted is an item macOS is drawing."""
        after = menu_bar_item_count()

        if menu_bar_is_drawn(before, after):
            print(f"menu bar: item drawn (items {before} -> {after})", flush=True)

            if not showing_window:
                _set_activation_policy(accessory=True)

            return

        print(f"menu bar: created but macOS is not drawing it (items {before} -> "
              f"{after}); falling back to the window", flush=True)
        menubar_module.remove(_menu_bar["controller"])
        _menu_bar["controller"] = None
        fall_back_to_the_window()

    def build():
        print(f"menu bar: building, window {'shown' if showing_window else 'hidden'}",
              flush=True)

        before = menu_bar_item_count()
        menubar_module = None

        try:
            sys.path.insert(0, HERE)
            import menubar

            menubar_module = menubar

            # Hold the controller: it owns the status item, and letting it be
            # collected takes the icon with it.
            _menu_bar["controller"] = menubar.install(
                menubar.Api(f"http://127.0.0.1:{api_port}"),
                handle, _bundle_path(), quit_app,
            )
            _menu_bar["installed"] = _menu_bar["controller"] is not None
        except Exception:
            # The traceback, not just the message: the one failure this has
            # actually had was an AttributeError three frames down, and the
            # message alone did not say where.
            print("menu bar unavailable:", file=sys.stderr)
            traceback.print_exc()

        print(f"menu bar: installed={_menu_bar['installed']}", flush=True)

        if not _menu_bar["installed"]:
            fall_back_to_the_window()
            return

        # Drawing happens a moment later, so the count cannot be compared yet.
        # Until it has been, the app keeps its Dock icon and its window: nothing
        # is taken away on the strength of an item that may never appear.
        if not _delay(MENU_BAR_GRACE, lambda: confirm_drawn(before, menubar_module)):
            confirm_drawn(before, menubar_module)

    _on_main_thread(build)


def _bundle_path():
    """Path to Audio2Text.app, for the login item to open."""
    for candidate in (
        os.path.expanduser("~/Applications/Audio2Text.app"),
        os.path.join(PROJECT_DIR, "dist", "Audio2Text.app"),
        "/Applications/Audio2Text.app",
    ):
        if os.path.exists(candidate):
            return candidate
    return os.path.expanduser("~/Applications/Audio2Text.app")


def _adopt_bundle_identity():
    """Make the Dock show our icon and name instead of Python's.

    The bundle executable hands off to venv/bin/python, which lives outside the
    bundle, so AppKit resolves the main bundle to the Python framework. Setting
    both by hand is cheaper than shipping a launcher binary.
    """
    icon = os.path.join(HERE, "Audio2Text.icns")

    try:
        from AppKit import NSApplication, NSImage
        from Foundation import NSBundle
    except ImportError:
        return

    try:
        bundle = NSBundle.mainBundle()
        info = bundle.localizedInfoDictionary() or bundle.infoDictionary()

        if info is not None:
            info["CFBundleName"] = "Audio2Text"

        if os.path.exists(icon):
            image = NSImage.alloc().initWithContentsOfFile_(icon)

            if image is not None:
                NSApplication.sharedApplication().setApplicationIconImage_(image)
    except Exception:
        # Cosmetic only — never block startup over it.
        pass


if __name__ == "__main__":
    main()
