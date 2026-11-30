import Cocoa
import CoreGraphics
import OSLog
import WebKit

/// Dedicated, *opaque* titlebar strip that lives above the WKWebView (not
/// on top of it). Putting it in its own row makes the drag region a plain
/// NSView region that AppKit can move the window from — overlaying the
/// WebView never worked reliably because WKWebView's hosting layer eats
/// mouse-down events before ``mouseDownCanMoveWindow`` is consulted.
final class TitleBarStripView: NSView {
    private var expandedFrames: (normal: NSRect, expanded: NSRect)?

    override var isFlipped: Bool { true }
    override var mouseDownCanMoveWindow: Bool { true }
    /// Cosmetic only — the background colour. Drawn here (instead of via
    /// CSS) so the strip is a real, independent view the window manager can
    /// drag from.
    var fillColor: NSColor = NSColor(srgbRed: 0.094, green: 0.094, blue: 0.094, alpha: 1.0)
    var borderColor: NSColor = NSColor(srgbRed: 0.165, green: 0.165, blue: 0.165, alpha: 1.0)

    override func draw(_ dirtyRect: NSRect) {
        fillColor.setFill()
        bounds.fill()
        borderColor.setFill()
        NSRect(x: 0, y: bounds.height - 1, width: bounds.width, height: 1).fill()
    }

    override func mouseDown(with event: NSEvent) {
        guard let window, bounds.contains(convert(event.locationInWindow, from: nil)) else {
            super.mouseDown(with: event)
            return
        }
        if event.clickCount == 2 {
            toggleVisibleFrame(of: window)
        } else if event.clickCount == 1 {
            window.performDrag(with: event)
        }
    }

    private func toggleVisibleFrame(of window: NSWindow) {
        guard !window.styleMask.contains(.fullScreen), let screen = window.screen else { return }
        let frame = window.frame
        if let saved = expandedFrames, frame == saved.expanded {
            expandedFrames = nil
            window.setFrame(saved.normal, display: true)
        } else {
            // A manual move or resize starts a new pair of clicks.
            expandedFrames = nil
            let available = screen.visibleFrame
            guard frame != available else { return }
            window.setFrame(available, display: true)
            expandedFrames = (normal: frame, expanded: window.frame)
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate, WKUIDelegate, WKNavigationDelegate, WKScriptMessageHandler {
    private let lifecycleLog = Logger(subsystem: "local.codeagents.app", category: "lifecycle")
    private let launchStartedAt = ProcessInfo.processInfo.systemUptime
    private var recordedFirstNavigation = false
    private let codeagentsRoot: String
    private let webView: WKWebView = {
        let config = WKWebViewConfiguration()
        return WKWebView(frame: .zero, configuration: config)
    }()
    private var window: NSWindow?
    private var stopping = false
    private let serviceQueue = DispatchQueue(label: "codeagents.launcher", qos: .userInitiated)

    override init() {
        self.codeagentsRoot = Bundle.main.object(forInfoDictionaryKey: "CodeAgentsRoot") as? String
            ?? FileManager.default.currentDirectoryPath
        super.init()
    }

    // Workspace defaults to ~/CodeAgents (auto-created). We deliberately
    // avoid $HOME so the agent never wanders into ~/Documents, ~/Desktop or
    // ~/Downloads — those directories are TCC-protected and trigger a wall
    // of "App wants to access ..." prompts on macOS.
    private var workspacePath: String {
        if let s = UserDefaults.standard.string(forKey: "workspacePath"), !s.isEmpty {
            return s
        }
        let dir = NSHomeDirectory() + "/CodeAgents"
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        return dir
    }

    func applicationDidFinishLaunching(_: Notification) {
        webView.navigationDelegate = self
        buildUI()
        exec(["start"]) { _ in }
        loadChatUI()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_: NSApplication) -> Bool { true }

    func applicationShouldTerminate(_: NSApplication) -> NSApplication.TerminateReply {
        if stopping { return .terminateLater }
        stopServices {
            NSApp.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    private func buildUI() {
        // The full-size content view places the native traffic lights
        // over the title strip. The WebView starts below the strip.
        let w = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1100, height: 760),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered, defer: false)
        w.title = "CodeAgents"
        w.center()
        w.isReleasedWhenClosed = false
        w.minSize = NSSize(width: 720, height: 520)
        w.titlebarAppearsTransparent = true
        w.titleVisibility = .hidden
        w.styleMask.insert(.titled)
        // TitleBarStripView already handles dragging. Keep mouse events over
        // the embedded web app available to its interactive header and body.
        w.isMovableByWindowBackground = false

        webView.translatesAutoresizingMaskIntoConstraints = false
        webView.uiDelegate = self
        // JS bridge: window.webkit.messageHandlers.codeagents.postMessage(...)
        // The Esc → Exit dialog in the GUI sends {action: "quit"} here;
        // we close the window which then triggers graceful shutdown.
        webView.configuration.userContentController.add(self, name: "codeagents")
        // Advertise what this launcher can do *before* the page scripts run,
        // so the GUI only shows e.g. "Browse…" when the native folder picker
        // is actually available (see gui/src/lib/bridge.ts).
        let features = WKUserScript(
            source: "window.__codeagentsNative = {features: [\"pickFolder\", \"quit\", \"dialogs\", \"openExternal\"]};",
            injectionTime: .atDocumentStart,
            forMainFrameOnly: true)
        webView.configuration.userContentController.addUserScript(features)

        let content = NSView()
        // Titlebar strip lives in its own row above the WebView — NOT on top
        // of it. This is the only configuration where dragging is reliable,
        // because the strip occupies space the WebView never sees.
        let titleStrip = TitleBarStripView()
        titleStrip.translatesAutoresizingMaskIntoConstraints = false
        titleStrip.wantsLayer = true
        content.addSubview(titleStrip)
        content.addSubview(webView)

        NSLayoutConstraint.activate([
            titleStrip.topAnchor.constraint(equalTo: content.topAnchor),
            titleStrip.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            titleStrip.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            titleStrip.heightAnchor.constraint(equalToConstant: 28),

            webView.topAnchor.constraint(equalTo: titleStrip.bottomAnchor),
            webView.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            webView.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            webView.trailingAnchor.constraint(equalTo: content.trailingAnchor),
        ])

        w.contentView = content
        w.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        window = w
    }

    private func loadChatUI() {
        // Show a dark "Starting CodeAgents…" splash so the user doesn't
        // stare at a blank white WebView while ca-services boots Ollama.
        let splash = """
        <!doctype html><html><head><meta charset="utf-8"><style>
        html,body{margin:0;height:100%;background:#0d0d0d;color:#cfcfcf;
        font-family:-apple-system,Geist,sans-serif;display:flex;
        align-items:center;justify-content:center;flex-direction:column;}
        .dot{width:8px;height:8px;background:#4ea1ff;margin:0 3px;
        display:inline-block;border-radius:50%;animation:p 1s infinite;}
        .dot:nth-child(2){animation-delay:.15s}.dot:nth-child(3){animation-delay:.3s}
        @keyframes p{0%,100%{opacity:.3}50%{opacity:1}}
        </style></head><body>
        <div style="margin-bottom:14px;letter-spacing:1px;font-size:13px;">
        Starting CodeAgents…</div>
        <div><span class="dot"></span><span class="dot"></span><span class="dot"></span></div>
        </body></html>
        """
        webView.loadHTMLString(splash, baseURL: nil)
        // Poll /health until the API answers, THEN load /ui/. Without this
        // the WebView raced ca-services start and rendered a blank white
        // page (WKWebView's default ERR_CONNECTION_REFUSED page) which
        // looked like a hard crash. Cap the wait at ~30s so a truly broken
        // backend still surfaces an error rather than spinning forever.
        waitForHealth(remainingTries: 60) { [weak self] _ in
            guard let self = self else { return }
            let target = URL(string: "http://127.0.0.1:8765/ui/")!
            self.webView.load(URLRequest(url: target))
        }
    }

    private func waitForHealth(remainingTries: Int, completion: @escaping (Bool) -> Void) {
        guard remainingTries > 0 else { completion(false); return }
        guard let url = URL(string: "http://127.0.0.1:8765/health") else {
            completion(false); return
        }
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.0
        URLSession.shared.dataTask(with: req) { [weak self] data, response, _ in
            let ok: Bool = {
                guard let http = response as? HTTPURLResponse else { return false }
                return http.statusCode == 200 && (data?.isEmpty == false)
            }()
            if ok {
                DispatchQueue.main.async { completion(true) }
            } else {
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                    self?.waitForHealth(remainingTries: remainingTries - 1, completion: completion)
                }
            }
        }.resume()
    }

    // The web GUI calls window.close() from its Esc → Exit dialog. By
    // default WKWebView ignores window.close(); implementing this delegate
    // method tears the window down, which (combined with
    // applicationShouldTerminateAfterLastWindowClosed = true) makes the
    // launcher run its `ca-services stop` cleanup and quit the app.
    func webViewDidClose(_ webView: WKWebView) {
        DispatchQueue.main.async { [weak self] in
            self?.window?.performClose(nil)
        }
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard !recordedFirstNavigation, webView.url?.host == "127.0.0.1",
              webView.url?.path == "/ui" || webView.url?.path == "/ui/" else { return }
        recordedFirstNavigation = true
        let elapsed = ProcessInfo.processInfo.systemUptime - launchStartedAt
        lifecycleLog.notice("First UI navigation finished in \(elapsed, privacy: .public) s")
    }

    // JS bridge entrypoint: window.webkit.messageHandlers.codeagents.postMessage(…)
    //   {action: "quit"}                      → stop services and exit
    //   {type: "pickFolder", requestId: "…"}  → NSOpenPanel (directories only);
    //       answered via window.__codeagentsBridge.resolve(requestId, path|null)
    func userContentController(
        _ userContentController: WKUserContentController,
        didReceive message: WKScriptMessage
    ) {
        guard message.name == "codeagents" else { return }
        let dict = message.body as? [String: Any]
        if let type = dict?["type"] as? String {
            switch type {
            case "pickFolder":
                let requestId: String
                if let s = dict?["requestId"] as? String {
                    requestId = s
                } else if let n = dict?["requestId"] as? NSNumber {
                    requestId = n.stringValue
                } else {
                    return
                }
                pickFolder(requestId: requestId)
            case "quit":
                quitNow()
            default:
                break
            }
            return
        }
        let action: String
        if let a = dict?["action"] as? String {
            action = a
        } else if let raw = message.body as? String {
            action = raw
        } else {
            return
        }
        switch action {
        case "quit":
            quitNow()
        default:
            break
        }
    }

    private func quitNow() {
        // We deliberately bypass NSApp.terminate(_:) here. Going through
        // AppKit's terminate path was unreliable: WKWebView would tear
        // down the JS context (the GUI shows "Load failed"), the window
        // would be re-created by the run loop, and the app stayed alive
        // until force-quit. Instead we shut services down on a worker
        // thread and call exit() — that always kills our process.
        guard !stopping else { return }
        stopServices { exit(0) }
    }

    private func stopServices(then finish: @escaping () -> Void) {
        stopping = true
        let start = ProcessInfo.processInfo.systemUptime
        // Queue stop after any start/restart. ca-services can spend 3s
        // stopping its daemon and 10s stopping the two owned services.
        serviceQueue.async {
            let result = self.runProcess(["stop"], timeout: 18)
            let elapsed = ProcessInfo.processInfo.systemUptime - start
            self.lifecycleLog.notice("Service stop finished in \(elapsed, privacy: .public) s: \(result)")
            DispatchQueue.main.async { finish() }
        }
    }

    /// "Browse…" in the GUI's New-project dialog.
    private func pickFolder(requestId: String) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = "Choose"
        panel.message = "Choose the project's working folder"
        panel.directoryURL = URL(fileURLWithPath: workspacePath)
        let finish: (NSApplication.ModalResponse) -> Void = { [weak self] response in
            let path: String? = response == .OK ? panel.url?.path : nil
            self?.resolveBridgeRequest(requestId, value: path)
        }
        if let window = window, window.attachedSheet == nil {
            panel.beginSheetModal(for: window, completionHandler: finish)
        } else {
            panel.begin(completionHandler: finish)
        }
    }

    /// Answer a pending JS bridge request. Arguments are JSON-encoded, so
    /// any path (quotes, backslashes, unicode) arrives intact.
    private func resolveBridgeRequest(_ requestId: String, value: String?) {
        let args: [Any] = [requestId, value ?? NSNull()]
        guard let data = try? JSONSerialization.data(withJSONObject: args),
              let json = String(data: data, encoding: .utf8) else { return }
        let js = "(function(a){var b=window.__codeagentsBridge;"
            + "if(b&&typeof b.resolve==='function'){b.resolve(a[0],a[1]);}})(\(json));"
        DispatchQueue.main.async { [weak self] in
            self?.webView.evaluateJavaScript(js, completionHandler: nil)
        }
    }

    // MARK: WKUIDelegate — native JS dialogs.
    // Without these, window.alert/confirm/prompt silently do nothing inside
    // WKWebView. The GUI uses in-app dialogs, but anything else that still
    // calls them (or a future page) now gets a real sheet.

    private func presentAlert(
        _ alert: NSAlert,
        completion: @escaping (NSApplication.ModalResponse) -> Void
    ) {
        if let window = window, window.attachedSheet == nil {
            alert.beginSheetModal(for: window, completionHandler: completion)
        } else {
            completion(alert.runModal())
        }
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptAlertPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping () -> Void
    ) {
        let alert = NSAlert()
        alert.messageText = message
        alert.addButton(withTitle: "OK")
        presentAlert(alert) { _ in completionHandler() }
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptConfirmPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping (Bool) -> Void
    ) {
        let alert = NSAlert()
        alert.messageText = message
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        presentAlert(alert) { response in
            completionHandler(response == .alertFirstButtonReturn)
        }
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptTextInputPanelWithPrompt prompt: String,
        defaultText: String?,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping (String?) -> Void
    ) {
        let alert = NSAlert()
        alert.messageText = prompt
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 300, height: 24))
        field.stringValue = defaultText ?? ""
        alert.accessoryView = field
        alert.window.initialFirstResponder = field
        presentAlert(alert) { response in
            completionHandler(response == .alertFirstButtonReturn ? field.stringValue : nil)
        }
    }

    // Links with target="_blank" (e.g. paper URLs in research answers) open
    // in the default browser instead of being silently dropped.
    func webView(
        _ webView: WKWebView,
        createWebViewWith configuration: WKWebViewConfiguration,
        for navigationAction: WKNavigationAction,
        windowFeatures: WKWindowFeatures
    ) -> WKWebView? {
        if let url = navigationAction.request.url,
           let scheme = url.scheme?.lowercased(),
           ["http", "https", "mailto"].contains(scheme) {
            NSWorkspace.shared.open(url)
        }
        return nil
    }

    // WKWebView swallows <input type="file"> by default. Implementing this
    // delegate method shows a real NSOpenPanel so the composer's attach
    // button works inside the bundled app.
    func webView(
        _ webView: WKWebView,
        runOpenPanelWith parameters: WKOpenPanelParameters,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping ([URL]?) -> Void
    ) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.allowedFileTypes = [
            "png", "jpg", "jpeg", "gif", "webp", "heic", "bmp",
            "pdf", "txt", "md", "csv", "json",
            // Recordings for audio-capable models (docs/audio.md).
            "wav", "mp3", "m4a", "aac", "ogg", "oga", "opus", "webm", "flac", "aif", "aiff", "caf",
        ]
        panel.begin { result in
            completionHandler(result == .OK ? panel.urls : nil)
        }
    }

    // Microphone for the composer's voice button. Our own UI
    // (http://127.0.0.1:8765) gets it without WebKit's extra per-page
    // prompt — macOS itself still asks once (NSMicrophoneUsageDescription);
    // any other origin, or a camera request, gets WebKit's prompt.
    @available(macOS 12.0, *)
    func webView(
        _ webView: WKWebView,
        requestMediaCapturePermissionFor origin: WKSecurityOrigin,
        initiatedByFrame frame: WKFrameInfo,
        type: WKMediaCaptureType,
        decisionHandler: @escaping (WKPermissionDecision) -> Void
    ) {
        let ownOrigin = origin.protocol == "http" && origin.host == "127.0.0.1" && origin.port == 8765
        decisionHandler(ownOrigin && type == .microphone ? .grant : .prompt)
    }

    @objc fileprivate func screenCaptureAccess() {
        if CGPreflightScreenCaptureAccess() {
            let alert = NSAlert()
            alert.messageText = "Доступ к записи экрана включён"
            alert.informativeText = "CodeAgents может делать снимки экрана."
            alert.runModal()
        } else if !CGRequestScreenCaptureAccess(),
                  let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc fileprivate func doStart() {
        exec(["start"]) { [weak self] _ in self?.loadChatUI() }
    }

    @objc fileprivate func doStop() {
        exec(["stop"]) { _ in }
    }

    @objc fileprivate func doRestart() {
        exec(["restart"]) { [weak self] _ in self?.loadChatUI() }
    }

    @objc fileprivate func doRefresh() {
        loadChatUI()
    }

    @objc fileprivate func chooseWorkspace() {
        let p = NSOpenPanel()
        p.canChooseFiles = false
        p.canChooseDirectories = true
        p.allowsMultipleSelection = false
        p.directoryURL = URL(fileURLWithPath: workspacePath)
        if p.runModal() == .OK, let url = p.url {
            UserDefaults.standard.set(url.path, forKey: "workspacePath")
            saveLauncherToml(url.path)
            exec(["restart"]) { [weak self] _ in self?.loadChatUI() }
        }
    }

    private func saveLauncherToml(_ path: String) {
        let dir = NSHomeDirectory() + "/.codeagents"
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        let body = "workspace = \"\(path.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\""))\"\n"
        let fp = dir + "/launcher.toml"
        try? body.write(toFile: fp, atomically: true, encoding: .utf8)
    }

    private func exec(_ args: [String], done: @escaping (String) -> Void) {
        guard !stopping else { return }
        // `restart` waits (up to 10 s) for the old processes to exit and
        // free their ports before starting again; don't cut it off early.
        let timeout: TimeInterval = args.contains("restart") ? 30.0 : 12.0
        serviceQueue.async { [weak self] in
            guard let self else { return }
            let out = self.runProcess(args, timeout: timeout)
            DispatchQueue.main.async { done(out) }
        }
    }

    /// Environment for ca-services (and through it Ollama and the backend):
    /// the app's own environment — OLLAMA_MODELS, OLLAMA_HOST,
    /// CODEAGENTS_CHATS_DIR, proxies, LANG, … — with Homebrew's bin dirs
    /// added to PATH (apps started from Finder get a minimal PATH) and HOME set.
    static func childEnvironment() -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        let preferred = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
        let current = (env["PATH"] ?? "").split(separator: ":").map(String.init).filter { !$0.isEmpty }
        var seen = Set<String>()
        env["PATH"] = (preferred + current).filter { seen.insert($0).inserted }.joined(separator: ":")
        if (env["HOME"] ?? "").isEmpty {
            env["HOME"] = NSHomeDirectory()
        }
        return env
    }

    private func runProcess(_ args: [String], timeout: TimeInterval = 12.0) -> String {
        guard let url = Bundle.main.resourceURL?.appendingPathComponent("ca-services"),
              FileManager.default.fileExists(atPath: url.path) else {
            return "error: ca-services binary not found"
        }
        let p = Process()
        p.executableURL = url
        var full = ["--root", codeagentsRoot, "--workspace", workspacePath]
        if let gui = Bundle.main.resourceURL?.appendingPathComponent("gui").path,
           FileManager.default.fileExists(atPath: gui + "/index.html") {
            full.append(contentsOf: ["--gui-dir", gui])
        }
        full.append(contentsOf: args)
        p.arguments = full
        p.environment = Self.childEnvironment()
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        do {
            try p.run()
        } catch {
            return "error: \(error)"
        }
        let deadline = Date().addingTimeInterval(timeout)
        while p.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }
        if p.isRunning {
            p.terminate()
            Thread.sleep(forTimeInterval: 0.2)
            if p.isRunning { kill(p.processIdentifier, SIGKILL) }
            return "error: timeout \(Int(timeout))s"
        }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        return String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
            ?? "(no output)"
    }
}

func buildMainMenu(delegate: AppDelegate) {
    let mainMenu = NSMenu()

    let appMenuItem = NSMenuItem()
    mainMenu.addItem(appMenuItem)
    let appMenu = NSMenu()
    appMenu.addItem(withTitle: "About CodeAgents",
                    action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)),
                    keyEquivalent: "")
    appMenu.addItem(.separator())
    let captureAccess = appMenu.addItem(withTitle: "Доступ к записи экрана…",
                                            action: #selector(AppDelegate.screenCaptureAccess),
                                            keyEquivalent: "")
    captureAccess.target = delegate
    appMenu.addItem(.separator())
    appMenu.addItem(withTitle: "Hide CodeAgents",
                    action: #selector(NSApplication.hide(_:)),
                    keyEquivalent: "h")
    let hideOthers = NSMenuItem(title: "Hide Others",
                                action: #selector(NSApplication.hideOtherApplications(_:)),
                                keyEquivalent: "h")
    hideOthers.keyEquivalentModifierMask = [.command, .option]
    appMenu.addItem(hideOthers)
    appMenu.addItem(withTitle: "Show All",
                    action: #selector(NSApplication.unhideAllApplications(_:)),
                    keyEquivalent: "")
    appMenu.addItem(.separator())
    appMenu.addItem(withTitle: "Quit CodeAgents",
                    action: #selector(NSApplication.terminate(_:)),
                    keyEquivalent: "q")
    appMenuItem.submenu = appMenu

    // Hidden Services submenu: kept off the visible chat surface but
    // available for power users that need to restart the daemons.
    let servicesItem = NSMenuItem()
    mainMenu.addItem(servicesItem)
    let servicesMenu = NSMenu(title: "Services")
    let startItem = NSMenuItem(title: "Start services",
                               action: #selector(AppDelegate.doStart),
                               keyEquivalent: "")
    startItem.target = delegate
    servicesMenu.addItem(startItem)
    let stopItem = NSMenuItem(title: "Stop services",
                              action: #selector(AppDelegate.doStop),
                              keyEquivalent: "")
    stopItem.target = delegate
    servicesMenu.addItem(stopItem)
    let restartItem = NSMenuItem(title: "Restart services",
                                 action: #selector(AppDelegate.doRestart),
                                 keyEquivalent: "r")
    restartItem.keyEquivalentModifierMask = [.command, .shift]
    restartItem.target = delegate
    servicesMenu.addItem(restartItem)
    let reloadItem = NSMenuItem(title: "Reload chat UI",
                                action: #selector(AppDelegate.doRefresh),
                                keyEquivalent: "r")
    reloadItem.target = delegate
    servicesMenu.addItem(reloadItem)
    servicesMenu.addItem(.separator())
    let workspaceItem = NSMenuItem(title: "Pin workspace folder…",
                                   action: #selector(AppDelegate.chooseWorkspace),
                                   keyEquivalent: "")
    workspaceItem.target = delegate
    servicesMenu.addItem(workspaceItem)
    servicesItem.submenu = servicesMenu

    // Standard Edit menu — without it, macOS doesn't route ⌘C/⌘V/⌘X/⌘A to
    // text inputs (including WKWebView's textareas), so users can't paste
    // into the composer or copy text out of the chat. Wiring the canonical
    // first-responder selectors restores expected behaviour.
    let editItem = NSMenuItem()
    mainMenu.addItem(editItem)
    let editMenu = NSMenu(title: "Edit")
    editMenu.addItem(withTitle: "Undo",
                     action: Selector(("undo:")),
                     keyEquivalent: "z")
    let redo = NSMenuItem(title: "Redo",
                          action: Selector(("redo:")),
                          keyEquivalent: "z")
    redo.keyEquivalentModifierMask = [.command, .shift]
    editMenu.addItem(redo)
    editMenu.addItem(.separator())
    editMenu.addItem(withTitle: "Cut",
                     action: #selector(NSText.cut(_:)),
                     keyEquivalent: "x")
    editMenu.addItem(withTitle: "Copy",
                     action: #selector(NSText.copy(_:)),
                     keyEquivalent: "c")
    editMenu.addItem(withTitle: "Paste",
                     action: #selector(NSText.paste(_:)),
                     keyEquivalent: "v")
    let pasteAndMatch = NSMenuItem(title: "Paste and Match Style",
                                   action: Selector(("pasteAsPlainText:")),
                                   keyEquivalent: "v")
    pasteAndMatch.keyEquivalentModifierMask = [.command, .option, .shift]
    editMenu.addItem(pasteAndMatch)
    editMenu.addItem(withTitle: "Delete",
                     action: #selector(NSText.delete(_:)),
                     keyEquivalent: "")
    editMenu.addItem(withTitle: "Select All",
                     action: #selector(NSText.selectAll(_:)),
                     keyEquivalent: "a")
    editItem.submenu = editMenu

    let windowMenuItem = NSMenuItem()
    mainMenu.addItem(windowMenuItem)
    let windowMenu = NSMenu(title: "Window")
    windowMenu.addItem(withTitle: "Minimize",
                       action: #selector(NSWindow.performMiniaturize(_:)),
                       keyEquivalent: "m")
    windowMenu.addItem(withTitle: "Zoom",
                       action: #selector(NSWindow.performZoom(_:)),
                       keyEquivalent: "")
    windowMenuItem.submenu = windowMenu
    NSApp.mainMenu = mainMenu
    NSApp.windowsMenu = windowMenu
}

let app = NSApplication.shared
let d = AppDelegate()
app.delegate = d
app.setActivationPolicy(.regular)
buildMainMenu(delegate: d)
app.run()
