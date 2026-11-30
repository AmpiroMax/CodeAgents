import AppKit
import WebKit

struct CheckError: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

@MainActor final class Smoke: NSObject, WKNavigationDelegate {
    let window: NSWindow
    let web: WKWebView
    let url: URL
    var denied: [String] = []
    var sent = 0

    init(url: URL) {
        self.url = url
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        web = WKWebView(frame: .zero, configuration: config)
        window = NSWindow(contentRect: NSRect(x: 20, y: 20, width: 1180, height: 740),
                          styleMask: [.titled, .closable], backing: .buffered, defer: false)
        super.init()
        window.title = "Isolated CodeAgents Dock Smoke"
        window.contentView = web
        web.navigationDelegate = self
    }

    nonisolated func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                             decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        MainActor.assumeIsolated {
            if let target = action.request.url, target.scheme == url.scheme,
               target.host == url.host, target.port == url.port {
                decisionHandler(.allow)
            } else {
                denied.append(action.request.url?.absoluteString ?? "missing URL")
                decisionHandler(.cancel)
            }
        }
    }

    func evaluate(_ script: String) async throws -> Any? {
        try await withCheckedThrowingContinuation { continuation in
            web.evaluateJavaScript(script) { result, error in
                if let error { continuation.resume(throwing: error) }
                else { continuation.resume(returning: result) }
            }
        }
    }

    func point(_ script: String, _ label: String) async throws -> [Double] {
        for _ in 0..<100 {
            if let coords = try? await evaluate(script) as? [Double], !coords.isEmpty {
                return coords
            }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        let report = try? await evaluate("({ready:document.readyState, text:document.body.innerText.slice(0,320), events:window.dockEvents || []})")
        throw CheckError("Timed out waiting for \(label): \(String(describing: report))")
    }

    func deliver(_ type: NSEvent.EventType, x: Double, y: Double) throws {
        let loc = web.convert(NSPoint(x: x, y: web.isFlipped ? y : web.bounds.height - y), to: nil)
        sent += 1
        guard let event = NSEvent.mouseEvent(with: type, location: loc, modifierFlags: [],
                    timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
                    context: nil, eventNumber: sent, clickCount: 1, pressure: type == .leftMouseUp ? 0 : 1) else {
            throw CheckError("Could not create window mouse event")
        }
        switch type {
        case .leftMouseDown: web.mouseDown(with: event)
        case .leftMouseDragged: web.mouseDragged(with: event)
        case .leftMouseUp: web.mouseUp(with: event)
        default: throw CheckError("Unsupported native event")
        }
    }

    func snapshot(_ filename: String) async throws {
        let image: NSImage = try await withCheckedThrowingContinuation { continuation in
            web.takeSnapshot(with: nil) { image, error in
                if let image { continuation.resume(returning: image) }
                else { continuation.resume(throwing: error ?? CheckError("WKWebView snapshot returned no image")) }
            }
        }
        guard let tiff = image.tiffRepresentation, let bitmap = NSBitmapImageRep(data: tiff),
              let png = bitmap.representation(using: .png, properties: [:]) else {
            throw CheckError("Could not encode WKWebView snapshot")
        }
        try png.write(to: URL(fileURLWithPath: filename))
    }

    func run() async throws {
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(web)
        web.load(URLRequest(url: url))
        let source = try await point("""
            (() => {
              const el = document.querySelector('[data-pane="chat"] .dock-grip');
              if (!el || !document.querySelector('[data-pane="plan"] li')) return null;
              const r = el.getBoundingClientRect();
              return r.width > 20 ? [r.left + 12, r.top + r.height/2] : null;
            })()
            """, "chat grip and plan")
        let textarea = try await point("""
            (() => {
              const el = document.querySelector('.composer-box textarea');
              if (!el || el.value !== '') return null;
              const style = getComputedStyle(el);
              return [el.getBoundingClientRect().height, parseFloat(style.lineHeight),
                      parseFloat(style.paddingTop), parseFloat(style.paddingBottom),
                      parseFloat(style.borderTopWidth), parseFloat(style.borderBottomWidth), el.scrollHeight];
            })()
            """, "empty composer textarea")
        guard textarea.count == 7, textarea[1] > 0 else { throw CheckError("Missing textarea dimensions") }
        let ratio = textarea[0] / textarea[1]
        let contentRatio = (textarea[0] - textarea[2...5].reduce(0, +)) / textarea[1]
        print("WKWebView textarea (empty): height \(textarea[0]) px, line-height \(textarea[1]) px, ratio \(ratio), content ratio \(contentRatio), scrollHeight \(textarea[6]) px")
        try await snapshot("wk-empty-composer.png")
        guard abs(ratio - 2) <= 0.15 else {
            throw CheckError("Expected an empty textarea near two lines, measured \(ratio)")
        }
        _ = try await evaluate("""
            window.dockEvents = [];
            for (const type of ["pointerdown", "pointermove", "pointerup"]) {
              window.addEventListener(type, event => window.dockEvents.push([
                type, event.isTrusted, event.clientX, event.clientY, event.target.closest('[data-pane]')?.dataset.pane
              ]), true);
            }
            true
            """)
        try deliver(.leftMouseDown, x: source[0], y: source[1])
        for i in 1...5 {
            try deliver(.leftMouseDragged, x: source[0] + Double(i) * 5, y: source[1])
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        let edge = try await point("""
            (() => {
              const region = document.querySelector('.dock-drop-region[data-anchor="plan"]');
              if (!region) return null;
              const r = region.getBoundingClientRect();
              return [r.left + r.width/2, r.bottom - 8];
            })()
            """, "plan drop region after native pointer capture")
        for i in 1...18 {
            let fraction = Double(i)/18
            try deliver(.leftMouseDragged, x: (source[0] + 25) * (1 - fraction) + edge[0] * fraction,
                        y: source[1] * (1 - fraction) + edge[1] * fraction)
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        let preview = try await point("""
            (() => {
              const el = document.querySelector('.dock-drop-preview');
              if (!el?.innerText.includes('Below')) return null;
              const r = el.getBoundingClientRect();
              return [r.x, r.y, r.width, r.height];
            })()
            """, "Below Plan preview from native pointer")
        try await snapshot("wk-live-preview.png")
        try deliver(.leftMouseUp, x: edge[0], y: edge[1])
        let landed = try await point("""
            (() => {
              if (document.querySelector('.dock-drop-preview')) return null;
              const chat = document.querySelector('[data-pane="chat"]').getBoundingClientRect();
              const plan = document.querySelector('[data-pane="plan"]').getBoundingClientRect();
              if (Math.abs(chat.top - plan.bottom) > 12 || chat.top < plan.top) return null;
              return [chat.x, chat.y, chat.width, chat.height];
            })()
            """, "chat below plan after native mouseup")
        guard zip(preview, landed).allSatisfy({ abs($0.0 - $0.1) <= 2 }) else {
            throw CheckError("Native preview \(preview) disagrees with the committed rectangle \(landed)")
        }
        guard try await evaluate("""
            dockEvents[0][0] === 'pointerdown' && dockEvents[0][4] === 'chat' &&
            ['pointerdown','pointermove','pointerup'].every(type =>
              dockEvents.some(event => event[0] === type && event[1]))
            """) as? Bool == true else {
            throw CheckError("Missing trusted WKWebView pointer event sequence")
        }
        // Resize while reading in the middle of a long chat. Earlier rows wrap
        // differently at the new width, but the visible message should stay put.
        let measureReader = """
            (() => {
              const view = document.querySelector('.timeline');
              const row = view?.querySelectorAll('[data-message-id]')[125];
              if (!row) return null;
              return [row.getBoundingClientRect().top - view.getBoundingClientRect().top, view.clientWidth];
            })()
            """
        _ = try await evaluate("""
            const view = document.querySelector('.timeline');
            const row = view.querySelectorAll('[data-message-id]')[125];
            view.scrollTop += row.getBoundingClientRect().top - view.getBoundingClientRect().top + 4;
            true
            """)
        try await Task.sleep(nanoseconds: 150_000_000)
        let beforeResize = try await point(measureReader, "message before resize")
        window.setContentSize(NSSize(width: 940, height: 740))
        try await Task.sleep(nanoseconds: 400_000_000)
        let afterResize = try await point(measureReader, "message after resize")
        guard abs(beforeResize[0] + 4) <= 2, abs(afterResize[0] - beforeResize[0]) <= 2,
              beforeResize[1] - afterResize[1] > 40 else {
            throw CheckError("Reading position after window resize: \(beforeResize) → \(afterResize)")
        }
        guard denied.isEmpty else { throw CheckError("Unexpected navigation: \(denied)") }
        print("Native WKWebView received trusted pointerdown, pointermove and pointerup. Chat moved below Plan and matched the preview rectangle.")
        window.orderOut(nil)
    }
}

guard CommandLine.arguments.count == 2,
      let url = URL(string: CommandLine.arguments[1]),
      url.scheme == "http", url.host == "127.0.0.1", url.port != nil else {
    fputs("Pass the isolated loopback fixture URL.\n", stderr)
    exit(2)
}
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
Task { @MainActor in
    do {
        try await Smoke(url: url).run()
        exit(0)
    } catch {
        fputs("WKWebView smoke: \(error)\n", stderr)
        exit(1)
    }
}
app.run()
