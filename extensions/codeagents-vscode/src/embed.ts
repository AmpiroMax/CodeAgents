/**
 * Session panel webview content: an iframe with the CodeAgents GUI in embed
 * mode (`/ui/?embed=vscode&project=<id>&chat=<id>`) plus a tiny relay script
 * between the iframe (postMessage) and the extension (acquireVsCodeApi).
 * Pure: no vscode imports.
 */
import { randomBytes } from "crypto";

export interface SessionPanelState {
    chatId: string;
    projectId: string | null;
    title: string;
}

export function parsePanelState(raw: unknown): SessionPanelState | undefined {
    if (typeof raw !== "object" || raw === null) {
        return undefined;
    }
    const r = raw as Record<string, unknown>;
    if (typeof r.chatId !== "string" || r.chatId === "") {
        return undefined;
    }
    return {
        chatId: r.chatId,
        projectId: typeof r.projectId === "string" && r.projectId !== "" ? r.projectId : null,
        title: typeof r.title === "string" && r.title !== "" ? r.title : "CodeAgents session",
    };
}

/** `${server}/ui/?embed=vscode&project=<pid>&chat=<cid>` */
export function buildEmbedUrl(serverUrl: string, projectId: string | null, chatId: string): string {
    const base = serverUrl.trim().replace(/\/+$/, "");
    const params = new URLSearchParams({ embed: "vscode" });
    if (projectId) {
        params.set("project", projectId);
    }
    params.set("chat", chatId);
    return `${base}/ui/?${params.toString()}`;
}

/** Port of an http(s) URL, defaulting to 80/443. */
export function urlPort(url: string): number {
    const u = new URL(url);
    if (u.port) {
        return Number(u.port);
    }
    return u.protocol === "https:" ? 443 : 80;
}

export function isLoopbackHost(hostname: string): boolean {
    const h = hostname.replace(/^\[|\]$/g, "").toLowerCase();
    return h === "localhost" || h === "::1" || /^127(?:\.\d{1,3}){3}$/.test(h);
}

export function makeNonce(): string {
    return randomBytes(18).toString("base64");
}

export function escapeHtml(s: string): string {
    return s
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

const LINE_SEP = new RegExp(String.fromCharCode(0x2028), "g");
const PARA_SEP = new RegExp(String.fromCharCode(0x2029), "g");

/** JSON safe to embed inside a `<script>` element. */
export function jsonForScript(value: unknown): string {
    return JSON.stringify(value)
        .replace(/</g, "\\u003c")
        .replace(/>/g, "\\u003e")
        .replace(/&/g, "\\u0026")
        .replace(LINE_SEP, "\\u2028")
        .replace(PARA_SEP, "\\u2029");
}

export interface SessionHtmlOptions {
    /** Full iframe URL (already passed through asExternalUri). */
    frameSrc: string;
    /** `webview.cspSource`. */
    cspSource: string;
    nonce: string;
    state: SessionPanelState;
    /** Shown in the "waiting" banner. */
    serverUrl: string;
    /** How long to wait for the GUI's `ready` before showing the banner. */
    waitMs?: number;
}

export function contentSecurityPolicy(frameOrigin: string, cspSource: string, nonce: string): string {
    return [
        "default-src 'none'",
        `frame-src ${frameOrigin}`,
        `script-src 'nonce-${nonce}'`,
        `style-src ${cspSource} 'unsafe-inline'`,
        `img-src ${cspSource} data:`,
        `font-src ${cspSource}`,
    ].join("; ");
}

export function renderSessionHtml(opts: SessionHtmlOptions): string {
    const frameOrigin = new URL(opts.frameSrc).origin;
    const config = {
        frameSrc: opts.frameSrc,
        frameOrigin,
        serverUrl: opts.serverUrl,
        state: opts.state,
        waitMs: opts.waitMs ?? 10_000,
    };
    const csp = contentSecurityPolicy(frameOrigin, opts.cspSource, opts.nonce);
    return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="${escapeHtml(csp)}">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>${escapeHtml(opts.state.title)}</title>
<style>
  html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: var(--vscode-editor-background); }
  #ca-frame { border: 0; width: 100%; height: 100%; display: block; }
  #ca-banner { position: absolute; top: 0; left: 0; right: 0; z-index: 10;
    display: flex; gap: 8px; align-items: center; padding: 6px 10px;
    font-family: var(--vscode-font-family); font-size: 12px;
    color: var(--vscode-notifications-foreground);
    background: var(--vscode-notifications-background);
    border-bottom: 1px solid var(--vscode-notifications-border, var(--vscode-widget-border, transparent));
    box-shadow: 0 2px 6px var(--vscode-widget-shadow, rgba(0, 0, 0, 0.3)); }
  #ca-banner[hidden] { display: none; }
  #ca-banner-text { flex: 1; }
  #ca-banner button { font: inherit; border: 0; padding: 3px 9px; border-radius: 2px; cursor: pointer;
    color: var(--vscode-button-foreground); background: var(--vscode-button-background); }
  #ca-banner button.secondary { color: var(--vscode-button-secondaryForeground);
    background: var(--vscode-button-secondaryBackground); }
</style>
</head>
<body>
<div id="ca-banner" role="status" hidden>
  <span id="ca-banner-text"></span>
  <button id="ca-retry" type="button">Retry</button>
  <button id="ca-start" type="button" class="secondary">Start Backend</button>
  <button id="ca-dismiss" type="button" class="secondary" title="Dismiss">✕</button>
</div>
<iframe id="ca-frame" title="${escapeHtml(opts.state.title)}"
  allow="clipboard-read; clipboard-write"></iframe>
<script type="application/json" id="ca-config">${jsonForScript(config)}</script>
<script nonce="${escapeHtml(opts.nonce)}">${RELAY_SCRIPT}</script>
</body>
</html>`;
}

/**
 * Relay running inside the webview.
 *  - iframe → extension: every GUI message is forwarded as `{source: "gui", message}`
 *    (only from the iframe's window and the server origin).
 *  - extension → iframe: `insertText` is queued until the GUI said `ready`
 *    (or, for GUIs that never do, until a grace period after `load`).
 */
const RELAY_SCRIPT = `
(function () {
  var vscode = acquireVsCodeApi();
  var cfg = JSON.parse(document.getElementById("ca-config").textContent);
  var frame = document.getElementById("ca-frame");
  var banner = document.getElementById("ca-banner");
  var bannerText = document.getElementById("ca-banner-text");
  var guiReady = false;
  var assumeReady = false;
  var pending = [];
  var waitTimer = null;
  var graceTimer = null;
  vscode.setState(cfg.state);

  function post(msg) { vscode.postMessage(msg); }
  function showBanner(text) { bannerText.textContent = text; banner.hidden = false; }
  function hideBanner() { banner.hidden = true; }
  function deliver(msg) {
    if (frame.contentWindow) { frame.contentWindow.postMessage(msg, cfg.frameOrigin); }
  }
  function flush() { var q = pending; pending = []; q.forEach(deliver); }
  function toGui(msg) {
    if (guiReady || assumeReady) { deliver(msg); } else { pending.push(msg); }
  }
  function armWait() {
    clearTimeout(waitTimer);
    waitTimer = setTimeout(function () {
      if (!guiReady) {
        showBanner("Waiting for the CodeAgents GUI at " + cfg.serverUrl +
          " \\u2014 is the backend running and serving /ui/ (codeagents serve --gui-dir \\u2026)?");
      }
    }, cfg.waitMs);
  }
  function load(src) {
    guiReady = false;
    assumeReady = false;
    clearTimeout(graceTimer);
    if (src) {
      cfg.frameSrc = src;
      cfg.frameOrigin = new URL(src).origin;
    }
    hideBanner();
    frame.src = cfg.frameSrc;
    armWait();
  }

  frame.addEventListener("load", function () {
    clearTimeout(graceTimer);
    graceTimer = setTimeout(function () {
      if (!guiReady) { assumeReady = true; flush(); }
    }, cfg.waitMs);
  });

  window.addEventListener("message", function (event) {
    var data = event.data;
    if (!data || typeof data !== "object" || typeof data.type !== "string") { return; }
    if (frame.contentWindow && event.source === frame.contentWindow) {
      if (event.origin !== cfg.frameOrigin) { return; }
      if (data.type === "ready") {
        guiReady = true;
        clearTimeout(waitTimer);
        clearTimeout(graceTimer);
        hideBanner();
        flush();
      }
      post({ source: "gui", message: data });
      return;
    }
    switch (data.type) {
      case "insertText":
        if (typeof data.text === "string") { toGui({ type: "insertText", text: data.text }); }
        break;
      case "reload":
        load(typeof data.frameSrc === "string" ? data.frameSrc : undefined);
        break;
      case "setState":
        if (data.state && typeof data.state === "object") { cfg.state = data.state; vscode.setState(data.state); }
        break;
      case "focus":
        frame.focus();
        break;
    }
  });

  window.addEventListener("focus", function () { frame.focus(); });
  document.getElementById("ca-retry").addEventListener("click", function () { load(); });
  document.getElementById("ca-start").addEventListener("click", function () {
    post({ source: "webview", type: "startBackend" });
  });
  document.getElementById("ca-dismiss").addEventListener("click", hideBanner);

  load();
  post({ source: "webview", type: "webviewReady" });
})();
`;
