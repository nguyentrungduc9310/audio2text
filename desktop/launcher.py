"""Desktop launcher: runs the API and UI as child processes inside a native window.

Started by the Audio2Text.app bundle. Picks free ports so it never collides with
a `./start.sh` session or the Docker container, waits for both servers to answer,
then hands the UI to a WebKit window.

The app lives in the menu bar rather than the Dock. Closing the window hides it
and leaves capture running, because automatic recording is worthless if it stops
the moment you tidy your screen. Quit from the menu bar to stop the servers.
"""

import atexit
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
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

_children = []

# Whether the menu bar came up. Closing the window is only safe to intercept
# when there is something left to reopen it from.
_menu_bar = {"installed": False, "controller": None}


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


def should_hide_on_close():
    """Whether closing the window should hide it and leave capture running.

    Only true once the menu bar is up. Hiding without one would leave a running
    app with no window, no Dock icon and no way to quit it.
    """
    return bool(_menu_bar["installed"])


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
            ["arch", "-arm64", sys.executable, script],
            env,
        )
    except OSError:
        _fail("Audio2Text was launched under Rosetta and could not switch to "
              "native arm64.")


def main():
    _ensure_native_arch()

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

    window = webview.create_window(
        "Audio2Text",
        f"http://127.0.0.1:{ui_port}",
        width=1440,
        height=960,
        min_size=(1024, 700),
    )

    # Closing the window used to stop the servers, which meant automatic capture
    # only ran while someone kept a window open — the one thing the feature is
    # supposed to remove. Hide it instead and let the menu bar bring it back.
    # Returning True cancels the close; see BrowserView.should_close.
    #
    # Only when there is a menu bar to reopen it from: without one, a hidden
    # window would leave no way to reach the app or quit it, so fall back to the
    # old behaviour of closing for real.
    def _hide_instead_of_closing():
        if not should_hide_on_close():
            return False
        window.hide()
        return True

    window.events.closing += _hide_instead_of_closing

    _adopt_bundle_identity()

    webview.start(_start_menu_bar, (api_port, window), private_mode=False)


def _start_menu_bar(api_port, window):
    """Put the app in the menu bar once the GUI loop is running.

    The menu bar is a convenience; transcription works without it. Any failure
    here must therefore stay contained — an early version raised inside AppKit
    and took the whole app down with it.
    """
    def quit_app():
        shutdown()
        os._exit(0)

    def build():
        try:
            sys.path.insert(0, HERE)
            import menubar

            # Hold the controller: it owns the status item, and letting it be
            # collected takes the icon with it.
            _menu_bar["controller"] = menubar.install(
                menubar.Api(f"http://127.0.0.1:{api_port}"),
                window, _bundle_path(), quit_app,
            )
            _menu_bar["installed"] = _menu_bar["controller"] is not None
        except Exception as exc:
            print(f"menu bar unavailable: {exc}", file=sys.stderr)

        if not _menu_bar["installed"]:
            # No menu bar means no way to reach a background app, so put the
            # icon back in the Dock and let closing the window quit as before.
            try:
                from AppKit import NSApplication, NSApplicationActivationPolicyRegular
                NSApplication.sharedApplication().setActivationPolicy_(
                    NSApplicationActivationPolicyRegular
                )
            except Exception:
                pass

    # webview.start() runs this callback on a worker thread, and NSStatusBar is
    # main-thread only: building the item anywhere else silently produces no
    # icon at all, which is exactly what happened the first time.
    try:
        from Foundation import NSOperationQueue
        NSOperationQueue.mainQueue().addOperationWithBlock_(build)
    except ImportError:
        build()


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
