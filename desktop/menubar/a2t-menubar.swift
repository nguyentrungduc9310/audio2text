// a2t-menubar — the menu bar item for Audio2Text, and the app the bundle runs.
//
// This exists because a status item built by desktop/menubar.py is never drawn.
// The bundle's executable used to be a shell script handing off to
// venv/bin/python, so the running process image was Apple's Python.app while
// LaunchServices had registered Audio2Text.app; macOS quietly declines to draw
// an item for a client that is not the app it launched. Measured four ways — see
// "The status item the system will not draw" in CLAUDE.md — and a compiled
// binary inside the bundle is the one that works. So the menu bar lives here.
//
//   a2t-menubar [--background]
//
// Everything else stays in Python. This spawns desktop/launcher.py, which runs
// the API, the UI and the window; reads ~/.audio2text/session.json to learn the
// API port; polls /meeting/status for what the menu should say; and asks for the
// window over the control socket named in that same file.
//
// The project directory comes from A2TProjectDirectory in Info.plist, written by
// build_app.sh, because the bundle is a wrapper around a checkout rather than a
// copy of one.

import AppKit
import Foundation

// MARK: - Configuration

let backgroundFlag = "--background"

let idleIcon = "🎙"
let recordingIcon = "🔴"
let workingIcon = "⚙️"
let readyIcon = "✅"

let launchAgentLabel = "com.climbfactory.audio2text"

let statusInterval: TimeInterval = 3.0
let sessionPollInterval: TimeInterval = 0.5
let sessionTimeout: TimeInterval = 180.0

func projectDirectory() -> String {
    if let configured = Bundle.main.object(forInfoDictionaryKey: "A2TProjectDirectory")
        as? String, !configured.isEmpty {
        return configured
    }

    // Running the binary straight out of the build directory, for a quick check.
    return FileManager.default.currentDirectoryPath
}

func sessionPath() -> String {
    (NSHomeDirectory() as NSString).appendingPathComponent(".audio2text/session.json")
}

func launchAgentPath() -> String {
    (NSHomeDirectory() as NSString)
        .appendingPathComponent("Library/LaunchAgents/\(launchAgentLabel).plist")
}

// MARK: - What the menu says

/// One line describing what the app is doing, for the top of the menu.
func statusTitle(_ state: [String: Any], ready: Bool) -> String {
    if state.isEmpty { return "Chưa kết nối được" }

    if state["recording"] as? Bool == true {
        return "Đang ghi — \(formatElapsed(state["elapsed"]))"
    }

    let working = state["status"] as? String ?? ""

    if !working.isEmpty && working != "idle" { return working }
    if ready { return outcomeText(state["last"] as? [String: Any]) }
    if state["in_call"] as? Bool == true { return "Đang có cuộc gọi — sắp tự ghi" }

    if state["available"] as? Bool != true {
        return state["unavailable_reason"] as? String ?? "Chưa ghi âm được"
    }

    return "Chưa ghi"
}

func statusIcon(_ state: [String: Any], ready: Bool) -> String {
    if state["recording"] as? Bool == true { return recordingIcon }

    let working = state["status"] as? String ?? ""

    if !working.isEmpty && working != "idle" { return workingIcon }
    if ready { return readyIcon }

    return idleIcon
}

func formatElapsed(_ value: Any?) -> String {
    let seconds = Int((value as? Double) ?? Double((value as? Int) ?? 0))
    return String(format: "%02d:%02d", seconds / 60, seconds % 60)
}

/// One line saying what came out of a finished meeting.
func outcomeText(_ report: [String: Any]?) -> String {
    guard let report else { return "Chưa ghi" }

    if let error = report["error"] as? String { return "Xử lý thất bại: \(error)" }
    if report["summary_error"] is String { return "Đã có biên bản, nhưng tóm tắt thất bại." }
    if report["translate_error"] is String { return "Đã tóm tắt, nhưng chưa dịch được." }
    if report["has_speech"] as? Bool != true { return "Bản ghi không có tiếng nói nào." }

    let segments = (report["segments"] as? Int) ?? 0

    return "Biên bản và tóm tắt đã sẵn sàng (\(segments) đoạn)."
}

func recordItemTitle(_ state: [String: Any]) -> String {
    state["recording"] as? Bool == true ? "Dừng và tạo biên bản" : "Ghi ngay"
}

/// The finished meeting the user has not been shown yet, if any.
func unopenedMeeting(_ report: [String: Any]?, opened: String) -> String {
    guard let directory = report?["directory"] as? String, !directory.isEmpty,
          directory != opened else { return "" }

    return directory
}

// MARK: - The Python side

/// The launcher process, its ports, and the socket that moves its window.
final class Session {
    let apiURL: String
    let controlPort: Int
    let controlToken: String
    let childPids: [Int32]

    init?(json: [String: Any]) {
        guard let apiURL = json["api_url"] as? String,
              let controlPort = json["control_port"] as? Int,
              let token = json["control_token"] as? String else { return nil }

        self.apiURL = apiURL
        self.controlPort = controlPort
        self.controlToken = token
        self.childPids = (json["child_pids"] as? [Int])?.map { Int32($0) } ?? []
    }

    /// Send one command to the launcher. Blocking, but only ever on localhost.
    @discardableResult
    func control(_ command: String) -> Bool {
        guard let connection = try? Socket(port: controlPort) else { return false }
        defer { connection.close() }

        return connection.send("\(controlToken) \(command)\n")
    }
}

/// The smallest TCP client that will do, so this file needs no dependencies.
final class Socket {
    private let descriptor: Int32

    init(port: Int) throws {
        descriptor = socket(AF_INET, SOCK_STREAM, 0)

        if descriptor < 0 { throw POSIXError(.EIO) }

        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = UInt16(port).bigEndian
        address.sin_addr.s_addr = inet_addr("127.0.0.1")

        let connected = withUnsafePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(descriptor, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }

        if connected < 0 {
            Darwin.close(descriptor)
            throw POSIXError(.ECONNREFUSED)
        }
    }

    func send(_ text: String) -> Bool {
        let bytes = Array(text.utf8)
        return bytes.withUnsafeBufferPointer { buffer in
            write(descriptor, buffer.baseAddress, buffer.count) == bytes.count
        }
    }

    func close() { Darwin.close(descriptor) }
}

// MARK: - The menu bar

final class MenuBar: NSObject, NSApplicationDelegate {
    private let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    private let menu = NSMenu()

    private let statusItem = NSMenuItem(title: "Đang khởi động…", action: nil, keyEquivalent: "")
    private let readyItem = NSMenuItem(title: "", action: nil, keyEquivalent: "")
    private let windowItem = NSMenuItem(title: "Mở cửa sổ", action: nil, keyEquivalent: "")
    private let recordItem = NSMenuItem(title: "Ghi ngay", action: nil, keyEquivalent: "")
    private let autoItem = NSMenuItem(title: "Tự động ghi", action: nil, keyEquivalent: "")
    private let folderItem = NSMenuItem(title: "Mở thư mục cuộc họp", action: nil,
                                        keyEquivalent: "")
    private let loginItem = NSMenuItem(title: "Tự khởi động cùng máy", action: nil,
                                       keyEquivalent: "")

    private var launcher: Process?
    private var session: Session?
    private var state: [String: Any] = [:]
    private var openedDirectory = ""
    private var readyDirectory = ""
    private var quitting = false

    private let background: Bool

    init(background: Bool) {
        self.background = background
        super.init()
    }

    func start() {
        buildMenu()
        startLauncher()
        waitForSession(deadline: Date().addingTimeInterval(sessionTimeout))
    }

    // MARK: menu

    private func buildMenu() {
        item.button?.title = idleIcon
        menu.autoenablesItems = false

        statusItem.isEnabled = false
        menu.addItem(statusItem)

        // Hidden until a meeting finishes. This is the click that a banner
        // notification was supposed to provide and never could.
        readyItem.isHidden = true
        add(readyItem, #selector(openReady))
        menu.addItem(.separator())
        add(windowItem, #selector(openWindow))
        add(recordItem, #selector(toggleRecord))
        add(autoItem, #selector(toggleAuto))
        add(folderItem, #selector(openFolder))
        menu.addItem(.separator())
        add(loginItem, #selector(toggleLogin))
        menu.addItem(.separator())
        add(NSMenuItem(title: "Thoát Audio2Text", action: nil, keyEquivalent: "q"),
            #selector(quitApp))

        item.menu = menu
    }

    private func add(_ entry: NSMenuItem, _ action: Selector) {
        entry.action = action
        entry.target = self
        menu.addItem(entry)
    }

    // MARK: the launcher

    private func startLauncher() {
        let project = projectDirectory()
        let python = "\(project)/venv/bin/python"
        let script = "\(project)/desktop/launcher.py"

        guard FileManager.default.isExecutableFile(atPath: python) else {
            fail("Không tìm thấy môi trường Python tại:\n\(python)\n\nChạy ./setup.sh trong "
                 + project + " rồi dựng lại app.")
            return
        }

        // A stale file from a crashed run would otherwise be read as this one's.
        try? FileManager.default.removeItem(atPath: sessionPath())

        var arguments = [script, "--external-menu-bar"]

        if background { arguments.append(backgroundFlag) }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: python)
        process.arguments = arguments
        process.currentDirectoryURL = URL(fileURLWithPath: project)
        process.terminationHandler = { [weak self] finished in
            DispatchQueue.main.async { self?.launcherDied(status: finished.terminationStatus) }
        }

        do {
            try process.run()
            launcher = process
        } catch {
            fail("Không chạy được Audio2Text:\n\(error.localizedDescription)")
        }
    }

    private func launcherDied(status: Int32) {
        if quitting { return }

        // Nothing left to control, and a menu bar item that lies about a running
        // app is worse than no app: say so and go.
        fail("Audio2Text đã dừng bất thường (mã \(status)).\n\nXem "
             + "~/Library/Logs/Audio2Text/launcher.log để biết vì sao.")
        NSApp.terminate(nil)
    }

    /// Poll for the session file the launcher writes once both servers answer.
    private func waitForSession(deadline: Date) {
        if let json = try? Data(contentsOf: URL(fileURLWithPath: sessionPath())),
           let parsed = try? JSONSerialization.jsonObject(with: json) as? [String: Any],
           let session = Session(json: parsed) {
            self.session = session
            statusItem.title = "Chưa ghi"
            refresh()
            Timer.scheduledTimer(withTimeInterval: statusInterval, repeats: true) { _ in
                self.refresh()
            }
            return
        }

        if Date() > deadline {
            fail("Audio2Text không khởi động xong trong \(Int(sessionTimeout)) giây.\n\nXem "
                 + "~/Library/Logs/Audio2Text/launcher.log.")
            return
        }

        Timer.scheduledTimer(withTimeInterval: sessionPollInterval, repeats: false) { _ in
            self.waitForSession(deadline: deadline)
        }
    }

    // MARK: the API

    private func api(_ path: String, method: String = "GET",
                     then finished: (([String: Any]) -> Void)? = nil) {
        guard let session, let url = URL(string: session.apiURL + path) else { return }

        var request = URLRequest(url: url, timeoutInterval: 5)
        request.httpMethod = method

        if method == "POST" {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = Data("{}".utf8)
        }

        URLSession.shared.dataTask(with: request) { data, _, _ in
            let parsed = data.flatMap {
                try? JSONSerialization.jsonObject(with: $0) as? [String: Any]
            }

            // A dead server degrades the menu; it never crashes the app.
            DispatchQueue.main.async { finished?(parsed ?? [:]) }
        }.resume()
    }

    private func refresh() {
        api("/meeting/status") { [weak self] state in
            guard let self else { return }

            self.state = state
            self.readyDirectory = unopenedMeeting(state["last"] as? [String: Any],
                                                  opened: self.openedDirectory)
            let ready = !self.readyDirectory.isEmpty

            self.item.button?.title = statusIcon(state, ready: ready)
            self.statusItem.title = statusTitle(state, ready: ready)
            self.readyItem.isHidden = !ready

            if ready {
                let name = (self.readyDirectory as NSString).lastPathComponent
                self.readyItem.title = "📂 Mở biên bản vừa xong: \(name)"
            }

            self.recordItem.title = recordItemTitle(state)
            self.recordItem.isEnabled = state["available"] as? Bool == true
            self.autoItem.state = state["auto"] as? Bool == true ? .on : .off
            self.loginItem.state = FileManager.default.fileExists(atPath: launchAgentPath())
                ? .on : .off
        }
    }

    // MARK: actions

    @objc private func openWindow() {
        session?.control("show")
    }

    @objc private func toggleRecord() {
        let recording = state["recording"] as? Bool == true

        api(recording ? "/meeting/stop" : "/meeting/start", method: "POST") { _ in
            self.refresh()
        }
    }

    @objc private func toggleAuto() {
        let enabled = state["auto"] as? Bool != true

        api("/meeting/auto?enabled=\(enabled)", method: "POST") { _ in self.refresh() }
    }

    @objc private func openFolder() {
        let directory = meetingsDirectory()

        try? FileManager.default.createDirectory(atPath: directory,
                                                withIntermediateDirectories: true)
        NSWorkspace.shared.open(URL(fileURLWithPath: directory))
    }

    @objc private func openReady() {
        let directory = readyDirectory

        // Marked as seen either way: a folder that has since been moved should
        // not leave the menu bar claiming news forever.
        openedDirectory = directory

        if !directory.isEmpty,
           FileManager.default.fileExists(atPath: directory) {
            NSWorkspace.shared.open(URL(fileURLWithPath: directory))
        }

        refresh()
    }

    @objc private func toggleLogin() {
        let path = launchAgentPath()

        if FileManager.default.fileExists(atPath: path) {
            try? FileManager.default.removeItem(atPath: path)
        } else {
            try? FileManager.default.createDirectory(
                atPath: (path as NSString).deletingLastPathComponent,
                withIntermediateDirectories: true)
            try? launchAgentPlist().write(toFile: path, atomically: true, encoding: .utf8)
        }

        refresh()
    }

    @objc private func quitApp() {
        NSApp.terminate(nil)
    }

    private func meetingsDirectory() -> String {
        if let override = ProcessInfo.processInfo.environment["A2T_MEETINGS_DIR"],
           !override.isEmpty {
            return (override as NSString).expandingTildeInPath
        }

        return (NSHomeDirectory() as NSString).appendingPathComponent("Meetings")
    }

    /// A login item that opens the bundle, so LaunchServices sets it up properly.
    ///
    /// `--args --background` is how a launch at login is told from somebody
    /// opening the app by hand: this one gets no window. Environment variables
    /// would not do — `open` starts the bundle in a fresh context.
    private func launchAgentPlist() -> String {
        let app = Bundle.main.bundlePath

        return """
        <?xml version="1.0" encoding="UTF-8"?>
        <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" \
        "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
        <plist version="1.0">
        <dict>
            <key>Label</key>          <string>\(launchAgentLabel)</string>
            <key>ProgramArguments</key>
            <array>
                <string>/usr/bin/open</string>
                <string>\(app)</string>
                <string>--args</string>
                <string>\(backgroundFlag)</string>
            </array>
            <key>RunAtLoad</key>      <true/>
        </dict>
        </plist>
        """
    }

    private func fail(_ message: String) {
        let alert = NSAlert()
        alert.alertStyle = .critical
        alert.messageText = "Audio2Text"
        alert.informativeText = message
        alert.addButton(withTitle: "Đóng")
        alert.runModal()
    }

    // MARK: shutting down

    /// Stop the launcher, and everything it started, before going.
    ///
    /// The control socket rather than a signal: the launcher's main thread sits
    /// inside NSApp.run() and never executes Python bytecode, so SIGTERM is never
    /// processed. It answers, then stops its own children — which SIGKILL here
    /// could not do, since they are spawned into their own sessions.
    func applicationWillTerminate(_ notification: Notification) {
        quitting = true

        guard let launcher, launcher.isRunning else { return }

        if session?.control("quit") == true {
            let deadline = Date().addingTimeInterval(5)

            while launcher.isRunning && Date() < deadline {
                usleep(100_000)
            }
        }

        if launcher.isRunning {
            // Last resort. The children are named in the session file precisely
            // because killing the launcher outright cannot reach them.
            for pid in session?.childPids ?? [] { kill(pid, SIGTERM) }
            launcher.terminate()
        }

        try? FileManager.default.removeItem(atPath: sessionPath())
    }
}

// MARK: - Entry point

let app = NSApplication.shared

// No Dock icon: the window belongs to the Python side, which shows and hides its
// own as the window comes and goes.
app.setActivationPolicy(.accessory)

let menuBar = MenuBar(background: CommandLine.arguments.contains(backgroundFlag))
app.delegate = menuBar
menuBar.start()
app.run()
