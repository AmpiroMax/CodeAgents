// Run in a macOS desktop session with permission to post mouse events.
// From the repository root:
//   scratch=$(mktemp -d)
//   sed '/^let app = NSApplication.shared$/,$d' scripts/macos/CodeAgentsApp.swift > "$scratch/main.swift"
//   cat tests/fixtures/titlebar_zoom.swift >> "$scratch/main.swift"
//   swiftc "$scratch/main.swift" -framework Cocoa -framework WebKit -o "$scratch/titlebar-zoom"
//   "$scratch/titlebar-zoom"
//
// Use the launcher's real window layout without running its service lifecycle.
extension AppDelegate {
    fileprivate func buildFixtureWindow() -> (NSWindow, WKWebView) {
        buildUI()
        window!.title = "CodeAgents title bar regression"
        return (window!, webView)
    }
}

private struct FixtureFailure: Error, CustomStringConvertible {
    let description: String
}

private func require(_ condition: @autoclosure () -> Bool, _ message: String) throws {
    guard condition() else { throw FixtureFailure(description: message) }
}

private final class ButtonProbe: NSObject {
    var clicks = 0

    @objc func clicked(_: NSButton) {
        clicks += 1
    }
}

@MainActor
private func click(_ count: Int, at point: NSPoint, in window: NSWindow) async throws {
    let quartzPoint = CGPoint(x: point.x, y: NSScreen.screens[0].frame.maxY - point.y)
    for number in 1...count {
        // Check the destination before each click. Leave other apps alone if focus changes.
        let front = NSWindow.windowNumber(at: point, belowWindowWithWindowNumber: 0)
        try require(NSApp.isActive && window.isKeyWindow && front == window.windowNumber,
                    "Fixture window \(window.windowNumber) must be active and frontmost at \(point). "
                    + "Found window \(front), active=\(NSApp.isActive), key=\(window.isKeyWindow), frame=\(window.frame).")
        for kind in [CGEventType.leftMouseDown, .leftMouseUp] {
            let event = CGEvent(mouseEventSource: nil, mouseType: kind,
                                mouseCursorPosition: quartzPoint, mouseButton: .left)!
            event.setIntegerValueField(.mouseEventClickState, value: Int64(number))
            event.post(tap: .cghidEventTap)
        }
        try await Task.sleep(nanoseconds: 60_000_000)
    }
    try await Task.sleep(nanoseconds: 250_000_000)
}

@MainActor
private func verifyTitleBar() async throws {
    try require(CGPreflightPostEventAccess(), "This process needs permission to post mouse events.")
    let pointer = CGEvent(source: nil)?.location
    let delegate = AppDelegate()
    let (window, webView) = delegate.buildFixtureWindow()
    defer {
        window.orderOut(nil)
        if let pointer { CGWarpMouseCursorPosition(pointer) }
    }
    webView.loadHTMLString("""
        <!doctype html><meta charset="utf-8">
        <body style="margin:0;min-height:100vh">
        <script>window.doubleClicks = 0; document.body.ondblclick = () => ++window.doubleClicks;</script>
        </body>
        """, baseURL: nil)
    var ready = false
    for _ in 0..<40 {
        if let count = try? await webView.evaluateJavaScript("window.doubleClicks ?? -1"), count as? Int == 0 {
            ready = true
            break
        }
        try await Task.sleep(nanoseconds: 50_000_000)
    }
    try require(ready, "The isolated WebKit page did not load.")

    var testedScreens = 0
    let probe = ButtonProbe()
    for screen in NSScreen.screens {
        let available = screen.visibleFrame
        guard available.width >= 860, available.height >= 580 else { continue }
        let original = NSRect(x: available.minX + 80, y: available.maxY - 550, width: 780, height: 550)
        let titlePoint = NSPoint(x: original.minX + 160, y: original.maxY - 12)
        window.setFrame(original, display: true)
        // Let WindowServer publish the new geometry before checking the click target.
        try await Task.sleep(nanoseconds: 120_000_000)
        try require(window.screen?.frame == screen.frame, "The fixture did not reach the requested screen.")

        try await click(1, at: titlePoint, in: window)
        try require(window.frame == original, "A single title click changed the frame.")
        try await click(2, at: titlePoint, in: window)
        try require(window.frame == available, "The title double-click did not fill the visible screen.")
        try require(!window.styleMask.contains(.fullScreen), "The double-click entered native fullscreen.")
        try await click(2, at: titlePoint, in: window)
        try require(window.frame == original, "The second title double-click did not restore the exact frame.")

        let bodyPoint = NSPoint(x: titlePoint.x, y: titlePoint.y - 100)
        let before = try await webView.evaluateJavaScript("window.doubleClicks ?? -1") as? Int
        try await click(2, at: bodyPoint, in: window)
        let after = try await webView.evaluateJavaScript("window.doubleClicks ?? -1") as? Int
        guard let before, before >= 0, after == before + 1, window.frame == original else {
            throw FixtureFailure(description: "The web content did not receive its double-click unchanged.")
        }

        for type in [NSWindow.ButtonType.closeButton, .miniaturizeButton, .zoomButton] {
            guard let button = window.standardWindowButton(type) else {
                throw FixtureFailure(description: "Missing native traffic-light button \(type.rawValue).")
            }
            // Observe real button actions without closing, minimizing, or entering fullscreen.
            button.target = probe
            button.action = #selector(ButtonProbe.clicked(_:))
            let count = probe.clicks
            let center = button.convert(NSPoint(x: button.bounds.midX, y: button.bounds.midY), to: nil)
            let point = window.convertPoint(toScreen: center)
            try await click(2, at: point, in: window)
            try require(probe.clicks > count && window.frame == original,
                        "The title strip intercepted traffic-light button \(type.rawValue).")
        }
        testedScreens += 1
    }
    try require(testedScreens > 0, "No screen could fit the fixture window.")
    print("Title-bar zoom, restore, WebKit and traffic-light routing passed on \(testedScreens) display(s).")
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
Task { @MainActor in
    do {
        try await verifyTitleBar()
        exit(0)
    } catch {
        fputs("Title-bar regression failed: \(error)\n", stderr)
        exit(1)
    }
}
app.run()
