#!/usr/bin/env node
// Headless page check behind the ``browser_check`` tool (see browser.py).
//
//   node browser_check.mjs '<json config>'
//
// Config (built by browser.py): {browser, headless_flag, no_sandbox, url,
// profile, keys: [{key, code, keyCode, text} | {wait}], click, wait_ms,
// timeout_ms, shots: {start, after}, extra_args: [chrome flags]}.
//
// Loads the page in a headless Chrome over the DevTools protocol (spoken on
// --remote-debugging-pipe, so no port is bound), lets it run, clicks it,
// presses the keys, and records uncaught exceptions, console errors, dialogs,
// hangs (with the JS location of the loop, via Debugger.pause), page info,
// pixel statistics (blank page / blank canvas, what changed) and
// before/after screenshots. Prints one JSON object on stdout; browser.py
// shapes it for the model. Ported from scripts/grade_game.mjs.

import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { inflateSync } from "node:zlib";

const cfg = JSON.parse(process.argv[2] || "{}");
const deadline = Date.now() + (cfg.timeout_ms || 45000);
const remaining = () => Math.max(0, deadline - Date.now());
const sleep = (ms) => new Promise((r) => setTimeout(r, Math.max(0, Math.min(ms, remaining()))));
const VIEW = { width: 1000, height: 900 };

class Timeout extends Error {}

const result = {
  nav_error: null,
  load_event: false,
  loaded: false,
  exceptions: [],
  console_errors: [],
  dialogs: [],
  hung: false,
  hung_stage: null,
  hung_at: null,
  crashed: false,
  start: null,
  after: null,
  // Share of screenshot pixels that changed while idle (500 ms after the
  // start shot) and after the click + keys; browser.py applies thresholds.
  change: { idle: null, input: null },
  screenshots: [],
  error: null,
};

let phase = "load";
const MAX_DISTINCT = 30;
const seen = new Map();
function record(list, entry) {
  const key = `${entry.text}@${entry.url}:${entry.line}`;
  const prev = seen.get(key);
  if (prev) { prev.count += 1; return; }
  if (list.length >= MAX_DISTINCT) return;
  const item = { ...entry, phase, count: 1 };
  seen.set(key, item);
  list.push(item);
}

// ── Browser + DevTools pipe ──────────────────────────────────────────────

const args = [
  cfg.headless_flag || "--headless=new",
  "--remote-debugging-pipe",
  `--user-data-dir=${cfg.profile}`,
  "--no-first-run",
  "--no-default-browser-check",
  "--disable-background-networking",
  "--disable-component-update",
  "--disable-default-apps",
  "--disable-extensions",
  "--disable-sync",
  "--disable-features=Translate,MediaRouter,OptimizationHints,DialMediaRouteProvider",
  "--mute-audio",
  "--hide-scrollbars",
  "--password-store=basic",
  "--use-mock-keychain",
  "--force-device-scale-factor=1",
  `--window-size=${VIEW.width},${VIEW.height}`,
  // Software rendering: with the GPU path a canvas drawn once (not every
  // frame) is missing from headless screenshots; SwiftShader keeps WebGL.
  "--disable-gpu",
  "--enable-unsafe-swiftshader",
];
if (cfg.no_sandbox) args.push("--no-sandbox");
for (const extra of cfg.extra_args || []) args.push(extra);
args.push("about:blank");

let stderrTail = "";
let finished = false;
const chrome = spawn(cfg.browser, args, { stdio: ["ignore", "ignore", "pipe", "pipe", "pipe"] });
chrome.stdio[2].on("data", (d) => { stderrTail = (stderrTail + d.toString()).slice(-2000); });
const toChrome = chrome.stdio[3];
const fromChrome = chrome.stdio[4];
toChrome.on("error", () => {});

const pending = new Map();
let nextId = 1;
let sessionId = null;

function failAll(err) {
  for (const { reject, timer } of pending.values()) { clearTimeout(timer); reject(err); }
  pending.clear();
}

chrome.on("error", (err) => { result.error = `cannot start browser: ${err.message}`; finish(); });
chrome.on("exit", (code, signal) => {
  if (finished) return;
  result.browser_exited = true;
  const why = `browser exited early (code ${code}, signal ${signal})`;
  const tail = stderrTail.trim().split("\n").slice(-3).join(" | ");
  failAll(new Error(tail ? `${why}: ${tail}` : why));
});

function send(method, params = {}, { timeout = 10000, session = sessionId } = {}) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    const ms = Math.max(1, Math.min(timeout, remaining()));
    const timer = setTimeout(() => {
      pending.delete(id);
      reject(new Timeout(`${method} did not answer in ${ms} ms`));
    }, ms);
    pending.set(id, { resolve, reject, timer });
    const msg = { id, method, params };
    if (session) msg.sessionId = session;
    toChrome.write(JSON.stringify(msg) + "\0");
  });
}

let chunks = [];
fromChrome.on("data", (chunk) => {
  let start = 0;
  let end;
  while ((end = chunk.indexOf(0, start)) !== -1) {
    chunks.push(chunk.subarray(start, end));
    const raw = Buffer.concat(chunks).toString("utf8");
    chunks = [];
    start = end + 1;
    try { dispatch(JSON.parse(raw)); } catch { /* ignore malformed frame */ }
  }
  if (start < chunk.length) chunks.push(chunk.subarray(start));
});

// ── Events ───────────────────────────────────────────────────────────────

let loadResolve = () => {};
const loadPromise = new Promise((r) => { loadResolve = r; });
let pauseResolve = null;
const scripts = new Map();

function dispatch(msg) {
  if (msg.id !== undefined) {
    const p = pending.get(msg.id);
    if (!p) return;
    pending.delete(msg.id);
    clearTimeout(p.timer);
    if (msg.error) p.reject(new Error(`${msg.error.message || "CDP error"}`));
    else p.resolve(msg.result || {});
    return;
  }
  if (sessionId && msg.sessionId && msg.sessionId !== sessionId) return;
  const params = msg.params || {};
  switch (msg.method) {
    case "Runtime.exceptionThrown": {
      const d = params.exceptionDetails || {};
      const ex = d.exception || {};
      let text = (ex.description || "").split("\n")[0];
      if (!text && ex.value !== undefined) text = `Uncaught ${String(ex.value)}`;
      if (!text) text = d.text || "Uncaught exception";
      const top = d.stackTrace?.callFrames?.[0];
      record(result.exceptions, top
        ? { text, url: top.url, line: top.lineNumber + 1, column: top.columnNumber + 1, function: top.functionName || "" }
        : { text, url: d.url || "", line: (d.lineNumber ?? -1) + 1, column: (d.columnNumber ?? -1) + 1, function: "" });
      break;
    }
    case "Runtime.consoleAPICalled": {
      if (params.type !== "error" && params.type !== "assert") break;
      const text = (params.args || [])
        .map((a) => (a.value !== undefined ? (typeof a.value === "string" ? a.value : JSON.stringify(a.value)) : a.description ?? a.unserializableValue ?? ""))
        .join(" ");
      const top = params.stackTrace?.callFrames?.[0];
      record(result.console_errors, { text: `console.${params.type}: ${text}`, url: top?.url || "", line: top ? top.lineNumber + 1 : 0, column: top ? top.columnNumber + 1 : 0, function: top?.functionName || "" });
      break;
    }
    case "Log.entryAdded": {
      const e = params.entry || {};
      if (e.level !== "error") break;
      if (/favicon\.ico/.test(e.url || "")) break;
      record(result.console_errors, { text: e.text || "", url: e.url || "", line: e.lineNumber !== undefined ? e.lineNumber + 1 : 0, column: 0, function: "", source: e.source || "" });
      break;
    }
    case "Page.loadEventFired":
      result.load_event = true;
      loadResolve();
      break;
    case "Page.javascriptDialogOpening":
      if (result.dialogs.length < 5) result.dialogs.push({ type: params.type, message: String(params.message || "").slice(0, 200), phase });
      send("Page.handleJavaScriptDialog", { accept: true }).catch(() => {});
      break;
    case "Debugger.scriptParsed":
      if (params.url) scripts.set(params.scriptId, params.url);
      break;
    case "Debugger.paused":
      if (pauseResolve) { pauseResolve(params); pauseResolve = null; }
      // A `debugger;` statement in the page must not stall the check.
      else send("Debugger.resume").catch(() => {});
      break;
    case "Inspector.targetCrashed":
      result.crashed = true;
      break;
    default:
      break;
  }
}

// ── Page helpers ─────────────────────────────────────────────────────────

// Injected before any page script: records what is drawn on 2D canvases so a
// canvas-only game can still be "read" (HUD text such as "Game Over"), and
// counts keyboard listeners. Listeners are counted, never wrapped, so
// removeEventListener keeps working.
const HOOK = `(() => {
  if (window.__codeagentsPageCheck) return;
  const st = { draws: 0, contexts: [], texts: new Map(), keyListeners: 0 };
  const rec = (s) => {
    s = String(s).replace(/\\s+/g, " ").trim();
    if (!s) return;
    st.texts.delete(s);
    st.texts.set(s, performance.now());
    if (st.texts.size > 60) st.texts.delete(st.texts.keys().next().value);
  };
  const P = window.CanvasRenderingContext2D && CanvasRenderingContext2D.prototype;
  if (P) {
    for (const name of ["fillText", "strokeText"]) {
      const orig = P[name];
      if (typeof orig === "function") P[name] = function (t, ...rest) { try { st.draws++; rec(t); } catch (e) {} return orig.call(this, t, ...rest); };
    }
    for (const name of ["fillRect", "strokeRect", "drawImage", "fill", "stroke", "putImageData"]) {
      const orig = P[name];
      if (typeof orig === "function") P[name] = function (...a) { st.draws++; return orig.apply(this, a); };
    }
  }
  const HC = window.HTMLCanvasElement && HTMLCanvasElement.prototype;
  if (HC && typeof HC.getContext === "function") {
    const orig = HC.getContext;
    HC.getContext = function (type, ...rest) {
      const ctx = orig.call(this, type, ...rest);
      try { if (ctx && !st.contexts.includes(String(type))) st.contexts.push(String(type)); } catch (e) {}
      return ctx;
    };
  }
  const ET = window.EventTarget && EventTarget.prototype;
  if (ET && typeof ET.addEventListener === "function") {
    const orig = ET.addEventListener;
    ET.addEventListener = function (type, ...rest) {
      try { if (/^key(down|up|press)$/.test(String(type))) st.keyListeners++; } catch (e) {}
      return orig.call(this, type, ...rest);
    };
  }
  st.latest = () => {
    let max = -1;
    for (const t of st.texts.values()) if (t > max) max = t;
    const out = [];
    for (const [s, t] of st.texts) if (t >= max - 30) out.push(s.slice(0, 80));
    return out.slice(-10);
  };
  Object.defineProperty(window, "__codeagentsPageCheck", { value: st, enumerable: false });
})();`;

const INFO = `(() => {
  const st = window.__codeagentsPageCheck;
  const cs = Array.from(document.querySelectorAll("canvas"));
  let big = null;
  for (const c of cs) if (!big || c.width * c.height > big.width * big.height) big = c;
  const r = big ? big.getBoundingClientRect() : null;
  const body = document.body;
  const props = [window.onkeydown, window.onkeyup, window.onkeypress, document.onkeydown, document.onkeyup,
    document.onkeypress, body && body.onkeydown, body && body.onkeyup];
  return {
    title: document.title || "",
    ready: document.readyState,
    text: body ? String(body.innerText || "").replace(/\\s+/g, " ").trim().slice(0, 600) : "",
    canvas: big ? { count: cs.length, width: big.width, height: big.height,
      x: r.left, y: r.top, w: r.width, h: r.height, visible: r.width > 0 && r.height > 0 } : null,
    canvas_text: st ? st.latest() : [],
    draws: st ? st.draws : 0,
    contexts: st ? st.contexts.slice(0, 5) : [],
    key_listeners: (st ? st.keyListeners : 0) + props.filter((f) => typeof f === "function").length,
  };
})()`;

// ── Pixels ───────────────────────────────────────────────────────────────

// Minimal PNG decoder for Chrome screenshots (8-bit, non-interlaced, gray /
// RGB / RGBA). Returns null for anything else; pixel stats are then omitted.
function decodePng(buf) {
  try {
    if (buf.length < 33 || buf.readUInt32BE(0) !== 0x89504e47) return null;
    let off = 8, width = 0, height = 0, depth = 0, ctype = 0, interlace = 0;
    const idat = [];
    while (off + 8 <= buf.length) {
      const len = buf.readUInt32BE(off);
      const type = buf.toString("ascii", off + 4, off + 8);
      const data = buf.subarray(off + 8, off + 8 + len);
      if (type === "IHDR") {
        width = data.readUInt32BE(0); height = data.readUInt32BE(4);
        depth = data[8]; ctype = data[9]; interlace = data[12];
      } else if (type === "IDAT") idat.push(data);
      else if (type === "IEND") break;
      off += 12 + len;
    }
    const ch = { 0: 1, 2: 3, 4: 2, 6: 4 }[ctype];
    if (depth !== 8 || !ch || interlace || !width || !height) return null;
    const raw = inflateSync(Buffer.concat(idat));
    const stride = width * ch;
    if (raw.length < height * (stride + 1)) return null;
    const out = Buffer.alloc(height * stride);
    let prev = Buffer.alloc(stride);
    for (let y = 0; y < height; y++) {
      const base = y * (stride + 1);
      const f = raw[base];
      const cur = out.subarray(y * stride, (y + 1) * stride);
      for (let x = 0; x < stride; x++) {
        const a = x >= ch ? cur[x - ch] : 0;
        const b = prev[x];
        const c = x >= ch ? prev[x - ch] : 0;
        let v = raw[base + 1 + x];
        if (f === 1) v += a;
        else if (f === 2) v += b;
        else if (f === 3) v += (a + b) >> 1;
        else if (f === 4) {
          const p = a + b - c;
          const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
          v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        }
        cur[x] = v & 255;
      }
      prev = cur;
    }
    return { width, height, ch, data: out };
  } catch {
    return null;
  }
}

const STEP = 2; // sample every 2nd pixel in both directions

function region(img, rect) {
  if (!rect) return { x0: 0, y0: 0, x1: img.width, y1: img.height };
  const x0 = Math.max(0, Math.floor(rect.x)), y0 = Math.max(0, Math.floor(rect.y));
  const x1 = Math.min(img.width, Math.ceil(rect.x + rect.w)), y1 = Math.min(img.height, Math.ceil(rect.y + rect.h));
  return x1 - x0 >= 4 && y1 - y0 >= 4 ? { x0, y0, x1, y1 } : null;
}

function rgb(img, x, y) {
  const i = (y * img.width + x) * img.ch;
  return img.ch >= 3 ? [img.data[i], img.data[i + 1], img.data[i + 2]] : [img.data[i], img.data[i], img.data[i]];
}

// Share of the most common (quantized) colour and the number of colours:
// a blank page or canvas is ~100 % one colour.
function pixelStats(img, rect) {
  const r = img && region(img, rect);
  if (!r) return null;
  const counts = new Map();
  let n = 0;
  for (let y = r.y0; y < r.y1; y += STEP) {
    for (let x = r.x0; x < r.x1; x += STEP) {
      const [R, G, B] = rgb(img, x, y);
      const key = ((R >> 3) << 10) | ((G >> 3) << 5) | (B >> 3);
      counts.set(key, (counts.get(key) || 0) + 1);
      n++;
    }
  }
  let top = 0;
  for (const v of counts.values()) if (v > top) top = v;
  return { dominant: n ? top / n : 1, colors: counts.size };
}

// Share of sampled pixels that differ noticeably between two screenshots.
function changedShare(a, b, rect) {
  if (!a || !b || a.width !== b.width || a.height !== b.height) return null;
  const r = region(a, rect);
  if (!r) return null;
  let n = 0, diff = 0;
  for (let y = r.y0; y < r.y1; y += STEP) {
    for (let x = r.x0; x < r.x1; x += STEP) {
      const p = rgb(a, x, y), q = rgb(b, x, y);
      if (Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]) + Math.abs(p[2] - q[2]) > 48) diff++;
      n++;
    }
  }
  return n ? diff / n : null;
}

function canvasRect(info) {
  const c = info?.canvas;
  return c?.visible ? { x: c.x, y: c.y, w: c.w, h: c.h } : null;
}

// ── Probing ──────────────────────────────────────────────────────────────

async function alive(ms = 5000) {
  try {
    await send("Runtime.evaluate", { expression: "1", returnByValue: true }, { timeout: ms });
    return true;
  } catch (err) {
    if (err instanceof Timeout) return false;
    throw err;
  }
}

async function locateHang(stage) {
  result.hung = true;
  result.hung_stage = stage;
  // The renderer is stuck in JS: Debugger.pause interrupts V8 and reports
  // where the loop is.
  const paused = new Promise((r) => { pauseResolve = r; });
  send("Debugger.pause", {}, { timeout: 3000 }).catch(() => {});
  const ev = await Promise.race([paused, sleep(3000).then(() => null)]);
  pauseResolve = null;
  // The innermost frame is wherever the pause landed inside the loop; the
  // callers usually name the loop itself.
  const frames = (ev?.callFrames || []).slice(0, 4).map((frame) => ({
    url: frame.url || scripts.get(frame.location?.scriptId) || "",
    line: (frame.location?.lineNumber ?? -1) + 1,
    column: (frame.location?.columnNumber ?? -1) + 1,
    function: frame.functionName || "",
  }));
  if (frames.length) {
    result.hung_at = frames[0];
    result.hung_stack = frames;
  }
}

async function snapshot(savePath) {
  if (!(await alive())) return null;
  const info = (await send("Runtime.evaluate", { expression: INFO, returnByValue: true }, { timeout: 5000 })).result?.value ?? null;
  const shot = await send("Page.captureScreenshot", { format: "png" }, { timeout: 10000 });
  const png = Buffer.from(shot.data || "", "base64");
  if (savePath) {
    writeFileSync(savePath, png);
    result.screenshots.push(savePath);
  }
  const img = decodePng(png);
  if (info && img) {
    info.pixels = { page: pixelStats(img, null), canvas: canvasRect(info) ? pixelStats(img, canvasRect(info)) : null };
  }
  return { info, img };
}

// Input events are acked by the renderer. A missing ack is a hang only when
// the page also stops answering Runtime.evaluate (full Chrome sometimes
// delays the ack of a key that scrolls the page).
async function input(method, params) {
  try {
    await send(method, params, { timeout: 3000 });
  } catch (err) {
    if (!(err instanceof Timeout)) throw err;
    if (!(await alive())) throw err;
  }
}

async function press(k) {
  if (k.wait !== undefined) { await sleep(k.wait); return; }
  const base = { key: k.key, code: k.code, windowsVirtualKeyCode: k.keyCode, nativeVirtualKeyCode: k.keyCode };
  const down = k.text ? { type: "keyDown", ...base, text: k.text, unmodifiedText: k.text } : { type: "rawKeyDown", ...base };
  await input("Input.dispatchKeyEvent", down);
  await sleep(120);
  await input("Input.dispatchKeyEvent", { type: "keyUp", ...base });
  await sleep(250);
}

const round = (v) => (v === null || v === undefined ? null : Math.round(v * 10000) / 10000);

// ── Output ───────────────────────────────────────────────────────────────

function finish() {
  if (finished) return;
  finished = true;
  clearTimeout(watchdog);
  failAll(new Error("finished"));
  process.stdout.write(JSON.stringify(result) + "\n", () => {
    try { chrome.kill("SIGKILL"); } catch {}
    process.exit(0);
  });
}

// Safety net: every DevTools call has its own timeout, but never outlive the
// overall budget (browser.py kills the whole process group a bit later).
const watchdog = setTimeout(() => {
  if (!result.error) result.error = "timeout: the page check did not finish in time";
  if (!result.after) result.hung = true;
  finish();
}, remaining());

// ── Main ─────────────────────────────────────────────────────────────────

async function main() {
  // Drive the tab the browser opened (a second, created tab can be treated
  // as a background tab by full Chrome and get throttled).
  let targetId = null;
  for (let i = 0; i < 20 && !targetId; i++) {
    const { targetInfos } = await send("Target.getTargets", {}, { session: null, timeout: 20000 });
    targetId = (targetInfos || []).find((t) => t.type === "page")?.targetId || null;
    if (!targetId) await sleep(100);
  }
  if (!targetId) ({ targetId } = await send("Target.createTarget", { url: "about:blank" }, { session: null }));
  const attached = await send("Target.attachToTarget", { targetId, flatten: true }, { session: null });
  sessionId = attached.sessionId;
  await Promise.all([
    send("Runtime.enable"),
    send("Log.enable"),
    send("Page.enable"),
    send("Debugger.enable"),
    send("Inspector.enable").catch(() => {}),
    send("Emulation.setDeviceMetricsOverride", { width: VIEW.width, height: VIEW.height, deviceScaleFactor: 1, mobile: false }),
    send("Emulation.setFocusEmulationEnabled", { enabled: true }).catch(() => {}),
    send("Page.addScriptToEvaluateOnNewDocument", { source: HOOK }),
  ]);

  // Load.
  let nav = null;
  try {
    nav = await send("Page.navigate", { url: cfg.url }, { timeout: 15000 });
  } catch (err) {
    if (!(err instanceof Timeout)) throw err;
  }
  if (nav?.errorText) {
    result.nav_error = nav.errorText;
    return;
  }
  const loadBy = Date.now() + 10000;
  while (!result.load_event && Date.now() < loadBy && remaining() > 0) {
    await Promise.race([loadPromise, sleep(1000)]);
    if (result.load_event) break;
    if (!(await alive())) { await locateHang("load"); return; }
  }
  await sleep(cfg.wait_ms ?? 1500);
  const start = await snapshot(cfg.shots?.start);
  if (!start) { await locateHang("load"); return; }
  result.start = start.info;
  result.loaded = !result.crashed && (result.load_event || ["interactive", "complete"].includes(start.info?.ready));
  await sleep(500);
  const idle = await snapshot(null);
  if (!idle) { await locateHang("load"); return; }
  result.change.idle = round(changedShare(start.img, idle.img, null));

  // Input: click the main canvas (or the page centre), then the keys.
  phase = "input";
  const c = start.info?.canvas;
  const x = c?.visible ? Math.min(Math.max(c.x + c.w / 2, 1), VIEW.width - 1) : VIEW.width / 2;
  const y = c?.visible ? Math.min(Math.max(c.y + c.h / 2, 1), VIEW.height - 1) : VIEW.height / 2;
  try {
    if (cfg.click !== false) {
      for (const type of ["mouseMoved", "mousePressed", "mouseReleased"]) {
        await input("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: type === "mouseMoved" ? 0 : 1 });
      }
    }
    for (const k of cfg.keys || []) await press(k);
  } catch (err) {
    if (err instanceof Timeout) { await locateHang("input"); return; }
    throw err;
  }
  await sleep(cfg.wait_ms ?? 1500);
  const after = await snapshot(cfg.shots?.after);
  if (!after) { await locateHang("input"); return; }
  result.after = after.info;
  result.change.input = round(changedShare(idle.img, after.img, null));
}

main()
  .catch((err) => { if (!result.error) result.error = String(err?.message || err); })
  .finally(finish);
