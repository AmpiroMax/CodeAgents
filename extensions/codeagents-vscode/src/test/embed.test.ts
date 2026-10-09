import assert from "node:assert/strict";
import { test } from "node:test";
import * as vm from "node:vm";
import {
    buildEmbedUrl,
    contentSecurityPolicy,
    isLoopbackHost,
    jsonForScript,
    parsePanelState,
    renderSessionHtml,
    urlPort,
} from "../embed";

/** Objects built inside the vm have another Object.prototype; compare plain copies. */
function plain(v: unknown): unknown {
    return v === undefined ? undefined : JSON.parse(JSON.stringify(v));
}

test("buildEmbedUrl follows the contract", () => {
    assert.equal(
        buildEmbedUrl("http://127.0.0.1:8765", "p1", "c1"),
        "http://127.0.0.1:8765/ui/?embed=vscode&project=p1&chat=c1"
    );
    assert.equal(
        buildEmbedUrl("http://127.0.0.1:8765///", null, "c 1&x"),
        "http://127.0.0.1:8765/ui/?embed=vscode&chat=c+1%26x"
    );
});

test("urlPort / isLoopbackHost", () => {
    assert.equal(urlPort("http://127.0.0.1:8765"), 8765);
    assert.equal(urlPort("http://example.com"), 80);
    assert.equal(urlPort("https://example.com/x"), 443);
    assert.equal(isLoopbackHost("localhost"), true);
    assert.equal(isLoopbackHost("127.0.0.1"), true);
    assert.equal(isLoopbackHost("127.1.2.3"), true);
    assert.equal(isLoopbackHost("[::1]"), true);
    assert.equal(isLoopbackHost("192.168.1.2"), false);
});

test("parsePanelState validates persisted state", () => {
    assert.deepEqual(parsePanelState({ chatId: "c", projectId: "p", title: "T" }), {
        chatId: "c",
        projectId: "p",
        title: "T",
    });
    assert.deepEqual(parsePanelState({ chatId: "c" }), { chatId: "c", projectId: null, title: "CodeAgents session" });
    assert.equal(parsePanelState({ projectId: "p" }), undefined);
    assert.equal(parsePanelState(undefined), undefined);
});

test("CSP allows exactly the server origin as frame source", () => {
    const csp = contentSecurityPolicy("http://127.0.0.1:8765", "vscode-resource:", "abc");
    assert.match(csp, /default-src 'none'/);
    assert.match(csp, /frame-src http:\/\/127\.0\.0\.1:8765(;|$)/);
    assert.match(csp, /script-src 'nonce-abc'/);
});

test("renderSessionHtml embeds the iframe, CSP and a parseable relay script", () => {
    const html = renderSessionHtml({
        frameSrc: "http://127.0.0.1:8765/ui/?embed=vscode&project=p&chat=c",
        cspSource: "https://file+.vscode-resource.vscode-cdn.net",
        nonce: "NONCE123",
        state: { chatId: "c", projectId: "p", title: "My <session>" },
        serverUrl: "http://127.0.0.1:8765",
    });
    assert.match(html, /<meta http-equiv="Content-Security-Policy" content="[^"]*frame-src http:\/\/127\.0\.0\.1:8765;/);
    assert.match(html, /<script nonce="NONCE123">/);
    assert.match(html, /<title>My &lt;session&gt;<\/title>/);
    assert.ok(!html.includes("My <session>"));
    // Every executable script carries the nonce; the config block is inert JSON.
    const scripts = [...html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
    assert.equal(scripts.length, 2);
    assert.match(scripts[0]?.[1] ?? "", /type="application\/json"/);
    const config = JSON.parse(scripts[0]?.[2] ?? "{}") as { frameOrigin: string; state: { title: string } };
    assert.equal(config.frameOrigin, "http://127.0.0.1:8765");
    assert.equal(config.state.title, "My <session>");
    // The relay must at least be valid JavaScript.
    assert.doesNotThrow(() => new vm.Script(scripts[1]?.[2] ?? ""));
});

test("relay script forwards GUI messages and queues insertText until ready", () => {
    const html = renderSessionHtml({
        frameSrc: "http://127.0.0.1:8765/ui/?embed=vscode&project=p&chat=c",
        cspSource: "x",
        nonce: "n",
        state: { chatId: "c", projectId: "p", title: "T" },
        serverUrl: "http://127.0.0.1:8765",
        waitMs: 50,
    });
    const scripts = [...html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
    const configText = scripts[0]?.[2] ?? "";
    const relay = scripts[1]?.[2] ?? "";

    // Minimal DOM / VS Code stand-ins.
    const toExtension: unknown[] = [];
    const toGui: Array<{ msg: unknown; origin: string }> = [];
    let state: unknown;
    const frameWindow = {
        postMessage: (msg: unknown, origin: string) => toGui.push({ msg: plain(msg), origin }),
    };
    const listeners: Record<string, Array<(e: unknown) => void>> = {};
    const el = (extra: Record<string, unknown> = {}) => ({
        hidden: true,
        textContent: "",
        addEventListener: () => undefined,
        focus: () => undefined,
        ...extra,
    });
    const frame = el({ contentWindow: frameWindow, src: "" });
    const elements: Record<string, unknown> = {
        "ca-config": { textContent: configText },
        "ca-frame": frame,
        "ca-banner": el(),
        "ca-banner-text": el(),
        "ca-retry": el(),
        "ca-start": el(),
        "ca-dismiss": el(),
    };
    const sandbox = {
        acquireVsCodeApi: () => ({
            postMessage: (m: unknown) => toExtension.push(plain(m)),
            setState: (s: unknown) => (state = plain(s)),
        }),
        document: { getElementById: (id: string) => elements[id] },
        window: {
            addEventListener: (type: string, fn: (e: unknown) => void) => (listeners[type] ??= []).push(fn),
        },
        URL,
        JSON,
        setTimeout: () => 0,
        clearTimeout: () => undefined,
    };
    vm.runInNewContext(relay, sandbox);
    const dispatch = (data: unknown, source: unknown, origin = "vscode-webview://x") =>
        (listeners.message ?? []).forEach((fn) => fn({ data, source, origin }));

    assert.deepEqual(state, { chatId: "c", projectId: "p", title: "T" });
    assert.equal((frame as unknown as { src: string }).src, "http://127.0.0.1:8765/ui/?embed=vscode&project=p&chat=c");
    assert.deepEqual(toExtension, [{ source: "webview", type: "webviewReady" }]);

    // Extension → GUI before ready: queued.
    dispatch({ type: "insertText", text: "hello" }, undefined);
    assert.equal(toGui.length, 0);

    // A message from the frame but a foreign origin is ignored.
    dispatch({ type: "openFile", path: "x" }, frameWindow, "http://evil.example");
    assert.equal(toExtension.length, 1);

    // GUI ready → queue flushed to the server origin, ready forwarded.
    dispatch({ type: "ready" }, frameWindow, "http://127.0.0.1:8765");
    assert.deepEqual(toGui, [{ msg: { type: "insertText", text: "hello" }, origin: "http://127.0.0.1:8765" }]);
    assert.deepEqual(toExtension[1], { source: "gui", message: { type: "ready" } });

    // GUI → extension relay.
    dispatch({ type: "openFile", path: "src/a.ts", line: 3 }, frameWindow, "http://127.0.0.1:8765");
    assert.deepEqual(toExtension[2], { source: "gui", message: { type: "openFile", path: "src/a.ts", line: 3 } });

    // After ready, insertText goes straight through.
    dispatch({ type: "insertText", text: "again" }, undefined);
    assert.deepEqual(toGui[1], { msg: { type: "insertText", text: "again" }, origin: "http://127.0.0.1:8765" });
});

test("jsonForScript cannot close the script element", () => {
    const s = jsonForScript({ t: "</script><script>alert(1)</script>" });
    assert.ok(!s.includes("</script>"));
    assert.deepEqual(JSON.parse(s), { t: "</script><script>alert(1)</script>" });
    const sep = String.fromCharCode(0x2028);
    assert.ok(!jsonForScript({ t: sep }).includes(sep));
});
