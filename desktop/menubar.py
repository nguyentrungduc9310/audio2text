"""Menu bar presence, so auto-capture does not depend on a window staying open.

Automatic recording is only worth anything if it is running when a meeting
starts, and the launcher used to tie the servers to the lifetime of the webview
window: close it and capture stopped. This puts Audio2Text in the menu bar
instead — the window becomes a thing you open when you want it, and closing it
hides it rather than shutting everything down.

The AppKit parts are deliberately thin. Anything worth testing lives in the pure
functions at the top.
"""

import json
import os
import subprocess
import urllib.error
import urllib.request

LAUNCH_AGENT_LABEL = "com.climbfactory.audio2text"

IDLE_ICON = "🎙"
RECORDING_ICON = "🔴"
WORKING_ICON = "⚙️"
READY_ICON = "✅"


# --- pure helpers -----------------------------------------------------------


def format_elapsed(seconds) -> str:
    seconds = int(seconds or 0)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def status_icon(state: dict, ready: bool = False) -> str:
    if state.get("recording"):
        return RECORDING_ICON
    if state.get("status") not in (None, "", "idle"):
        return WORKING_ICON
    if ready:
        return READY_ICON
    return IDLE_ICON


def status_title(state: dict, ready: bool = False) -> str:
    """One line describing what the app is doing, for the top of the menu."""
    if not state:
        return "Chưa kết nối được"
    if state.get("recording"):
        return f"Đang ghi — {format_elapsed(state.get('elapsed'))}"
    working = state.get("status")
    if working not in (None, "", "idle"):
        return working
    if ready:
        return outcome_text(state.get("last"))
    if state.get("in_call"):
        return "Đang có cuộc gọi — sắp tự ghi"
    if not state.get("available"):
        return state.get("unavailable_reason") or "Chưa ghi âm được"
    return "Chưa ghi"


def unopened_meeting(report: dict, opened: str) -> str:
    """The finished meeting the user has not been shown yet, if any.

    This is what the menu bar announces. Banner notifications cannot do the job:
    they belong to whichever bundle posted them, macOS decides that from the
    process image, and CPython re-execs itself into Python.app — so they arrived
    as "Python", unauthorised, and clicking them did nothing at all.
    """
    directory = (report or {}).get("directory")
    if not directory or directory == opened:
        return ""
    return directory


def ready_item_title(directory: str) -> str:
    return f"📂 Mở biên bản vừa xong: {os.path.basename(directory)}"


def outcome_text(report: dict) -> str:
    """One line saying what came out of a finished meeting."""
    report = report or {}
    if report.get("error"):
        return f"Xử lý thất bại: {report['error']}"
    if report.get("summary_error"):
        return "Đã có biên bản, nhưng tóm tắt thất bại."
    if report.get("translate_error"):
        return "Đã tóm tắt, nhưng chưa dịch được."
    if not report.get("has_speech"):
        return "Bản ghi không có tiếng nói nào."
    segments = report.get("segments") or 0
    return f"Biên bản và tóm tắt đã sẵn sàng ({segments} đoạn)."


def record_item_title(state: dict) -> str:
    return "Dừng và tạo biên bản" if state.get("recording") else "Ghi ngay"


def launch_agent_path() -> str:
    return os.path.expanduser(f"~/Library/LaunchAgents/{LAUNCH_AGENT_LABEL}.plist")


def launch_agent_plist(app_path: str) -> str:
    """A login item that opens the bundle, so LaunchServices sets it up properly.

    Launching the bundle rather than the Python entry point keeps the app's
    Info.plist in play — which is what lets it reach the microphone at all.

    `--args --background` is how the app tells a login launch from someone
    opening it by hand: this one gets no window. Everything after --args is
    handed to the app, and env vars would not do — `open` starts the bundle in a
    fresh LaunchServices context that inherits nothing from here.
    """
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>          <string>{LAUNCH_AGENT_LABEL}</string>
    <key>ProgramArguments</key>
    <array>
        <string>/usr/bin/open</string>
        <string>{app_path}</string>
        <string>--args</string>
        <string>--background</string>
    </array>
    <key>RunAtLoad</key>      <true/>
</dict>
</plist>
"""


def login_item_enabled() -> bool:
    return os.path.exists(launch_agent_path())


def set_login_item(enabled: bool, app_path: str) -> bool:
    """Add or remove the login item. Returns the state actually achieved."""
    path = launch_agent_path()
    try:
        if enabled:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as handle:
                handle.write(launch_agent_plist(app_path))
        elif os.path.exists(path):
            os.remove(path)
    except OSError:
        return login_item_enabled()
    return login_item_enabled()


# --- API access -------------------------------------------------------------


class Api:
    """Small HTTP client for the local server. Never raises at the call site."""

    def __init__(self, base_url: str, timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, path: str, method: str = "GET", payload=None) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            f"{self.base_url}{path}", data=data, method=method,
            headers={"Content-Type": "application/json"} if data else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode() or "{}")
        except (urllib.error.URLError, OSError, ValueError):
            return {}

    def status(self) -> dict:
        return self._request("/meeting/status")

    def start(self) -> dict:
        return self._request("/meeting/start", "POST", {})

    def stop(self) -> dict:
        return self._request("/meeting/stop", "POST", {})

    def set_auto(self, enabled: bool) -> dict:
        return self._request(f"/meeting/auto?enabled={str(enabled).lower()}", "POST", {})

    def meetings_dir(self) -> str:
        entries = self._request("/meeting/list?limit=1").get("meetings") or []
        if entries:
            return os.path.dirname(entries[0]["directory"])
        return os.path.expanduser(os.environ.get("A2T_MEETINGS_DIR", "~/Meetings"))


# --- AppKit wiring ----------------------------------------------------------


def remove(controller) -> None:
    """Take a status item back off the menu bar, and stop its timer.

    Needed because an item can be created successfully and still never be drawn;
    when that is detected there is no point leaving a timer polling the API every
    three seconds on behalf of something nobody can see.
    """
    if controller is None:
        return

    try:
        from AppKit import NSStatusBar
    except ImportError:
        return

    try:
        controller.timer.invalidate()
        NSStatusBar.systemStatusBar().removeStatusItem_(controller.item)
    except Exception:
        pass


def install(api: Api, window, app_path: str, on_quit):
    """Create the status item. Returns the controller, or None without AppKit."""
    try:
        import objc
        from AppKit import (
            NSApplication, NSMenu, NSMenuItem, NSStatusBar,
            NSVariableStatusItemLength, NSControlStateValueOn,
            NSControlStateValueOff,
        )
        from Foundation import NSObject, NSTimer
    except ImportError:
        return None

    class MenuController(NSObject):

        def setUp_(self, context):
            self.api = context["api"]
            self.window = context["window"]
            self.app_path = context["app_path"]
            self.on_quit = context["on_quit"]
            self.state = {}

            bar = NSStatusBar.systemStatusBar()
            self.item = bar.statusItemWithLength_(NSVariableStatusItemLength)
            self.item.button().setTitle_(IDLE_ICON)

            self.menu = NSMenu.alloc().init()
            self.menu.setAutoenablesItems_(False)

            self.statusItem = self.addItem("Đang khởi động…", None)
            self.statusItem.setEnabled_(False)
            # Hidden until a meeting finishes. This is the click that a banner
            # notification was supposed to provide and never could.
            self.readyItem = self.addItem("", "openReady:")
            self.readyItem.setHidden_(True)
            self.menu.addItem_(NSMenuItem.separatorItem())
            self.openItem = self.addItem("Mở cửa sổ", "openWindow:")
            self.recordItem = self.addItem("Ghi ngay", "toggleRecord:")
            self.autoItem = self.addItem("Tự động ghi", "toggleAuto:")
            self.folderItem = self.addItem("Mở thư mục cuộc họp", "openFolder:")
            self.menu.addItem_(NSMenuItem.separatorItem())
            self.loginItem = self.addItem("Tự khởi động cùng máy", "toggleLogin:")
            self.menu.addItem_(NSMenuItem.separatorItem())
            self.addItem("Thoát Audio2Text", "quitApp:")

            self.item.setMenu_(self.menu)

            # Own the application delegate, so quitting actually quits.
            #
            # pywebview answers applicationShouldTerminate: by asking every
            # window whether it may close, and ours says no — that is what keeps
            # capture running when the window is closed. The same answer was
            # also refusing Dock > Quit and Cmd+Q, leaving no way to quit at
            # all. Closing a window and quitting the app are different
            # questions, so they get different answers.
            NSApplication.sharedApplication().setDelegate_(self)

            # Prime this from whatever the server already finished, so a restart
            # does not announce yesterday's meeting as new.
            self.openedDirectory = (self.api.status().get("last") or {}).get("directory")
            self.readyDirectory = ""

            self.timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                3.0, self, "refresh:", None, True
            )
            self.refresh_(None)
            return self

        # PyObjC turns every method on an NSObject subclass into a selector, and
        # a selector named "addItem" cannot take two arguments. This one is for
        # Python callers only.
        @objc.python_method
        def addItem(self, title, action):
            entry = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                title, action, ""
            )
            if action:
                entry.setTarget_(self)
            self.menu.addItem_(entry)
            return entry

        # -- refresh

        def refresh_(self, _timer):
            self.state = self.api.status()
            self.readyDirectory = unopened_meeting(
                self.state.get("last"), self.openedDirectory
            )
            ready = bool(self.readyDirectory)

            self.item.button().setTitle_(status_icon(self.state, ready))
            self.statusItem.setTitle_(status_title(self.state, ready))
            self.readyItem.setHidden_(not ready)
            if ready:
                self.readyItem.setTitle_(ready_item_title(self.readyDirectory))
            self.recordItem.setTitle_(record_item_title(self.state))
            self.recordItem.setEnabled_(bool(self.state.get("available")))
            self.autoItem.setState_(
                NSControlStateValueOn if self.state.get("auto") else NSControlStateValueOff
            )
            self.loginItem.setState_(
                NSControlStateValueOn if login_item_enabled() else NSControlStateValueOff
            )

        # -- actions

        def openWindow_(self, _sender):
            try:
                self.window.show()
            except Exception:
                pass
            NSApplication.sharedApplication().activateIgnoringOtherApps_(True)

        def toggleRecord_(self, _sender):
            if self.state.get("recording"):
                self.api.stop()
            else:
                self.api.start()
            self.refresh_(None)

        def toggleAuto_(self, _sender):
            self.api.set_auto(not self.state.get("auto"))
            self.refresh_(None)

        def openFolder_(self, _sender):
            directory = self.api.meetings_dir()
            os.makedirs(directory, exist_ok=True)
            subprocess.run(["open", directory], check=False)

        def openReady_(self, _sender):
            directory = self.readyDirectory
            # Marked as seen either way: a folder that has since been moved
            # should not leave the menu bar claiming news forever.
            self.openedDirectory = directory
            if directory and os.path.isdir(directory):
                subprocess.run(["open", directory], check=False)
            self.refresh_(None)

        def toggleLogin_(self, _sender):
            set_login_item(not login_item_enabled(), self.app_path)
            self.refresh_(None)

        def quitApp_(self, _sender):
            self.on_quit()

        # -- application delegate

        def applicationShouldTerminate_(self, _app):
            # Reached by Dock > Quit and Cmd+Q. on_quit stops the servers and
            # exits, so this never returns.
            self.on_quit()
            return True

        def applicationSupportsSecureRestorableState_(self, _app):
            # pywebview's delegate answered this; ours has to as well, or macOS
            # logs a warning on every launch.
            return True

    controller = MenuController.alloc().init()
    return controller.setUp_({
        "api": api, "window": window, "app_path": app_path, "on_quit": on_quit,
    })
