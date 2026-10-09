#!/usr/bin/env node
// Smoke-test a browser game built by an agent: load index.html in headless
// Chrome via the DevTools protocol, press keys, collect uncaught exceptions
// and console errors, and save before/after screenshots.
//
//   node scripts/grade_game.mjs <index.html | http(s) url> <out-dir>
//
// Prints one JSON object: {exceptions, console_errors, changed, screenshots}.

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync, readdirSync, existsSync } from "node:fs";
import { tmpdir, homedir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [, , indexArg, outArg] = process.argv;
if (!indexArg || !outArg) {
  console.error("usage: grade_game.mjs <index.html> <out-dir>");
  process.exit(2);
}

function findShell() {
  const base = join(homedir(), "Library/Caches/ms-playwright");
  for (const dir of readdirSync(base).filter((d) => d.startsWith("chromium_headless_shell")).sort().reverse()) {
    for (const sub of readdirSync(join(base, dir))) {
      const candidate = join(base, dir, sub, "chrome-headless-shell");
      if (existsSync(candidate)) return candidate;
    }
  }
  throw new Error("chrome-headless-shell not found");
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const port = 9400 + Math.floor(Math.random() * 500);
const profile = mkdtempSync(join(tmpdir(), "grade-"));
const chrome = spawn(
  findShell(),
  [`--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, "--no-first-run",
   "--window-size=1000,900", "--allow-file-access-from-files", "about:blank"],
  { stdio: "ignore" },
);

const result = { exceptions: [], console_errors: [], changed: false, screenshots: [] };
let ws;
// A game stuck in a synchronous infinite loop never answers DevTools calls;
// report that as a hang instead of waiting forever.
const watchdog = setTimeout(() => {
  result.error = "timeout: page did not respond (infinite loop / hang?)";
  result.hung = true;
  try { chrome.kill("SIGKILL"); } catch {}
  try { rmSync(profile, { recursive: true, force: true }); } catch {}
  console.log(JSON.stringify(result));
  process.exit(0);
}, 45000);
try {
  let pageWs;
  for (let i = 0; i < 40 && !pageWs; i++) {
    await sleep(250);
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      pageWs = list.find((t) => t.type === "page")?.webSocketDebuggerUrl;
    } catch { /* not up yet */ }
  }
  if (!pageWs) throw new Error("devtools did not come up");

  ws = new WebSocket(pageWs);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  let nextId = 1;
  const pending = new Map();
  ws.onmessage = (msg) => {
    const data = JSON.parse(msg.data);
    if (data.id && pending.has(data.id)) {
      pending.get(data.id)(data.result ?? {});
      pending.delete(data.id);
    } else if (data.method === "Runtime.exceptionThrown") {
      const d = data.params.exceptionDetails;
      result.exceptions.push((d.exception?.description || d.text || "").slice(0, 400));
    } else if (data.method === "Runtime.consoleAPICalled" && data.params.type === "error") {
      result.console_errors.push(data.params.args.map((a) => a.value ?? a.description ?? "").join(" ").slice(0, 300));
    } else if (data.method === "Log.entryAdded" && data.params.entry.level === "error") {
      result.console_errors.push(`${data.params.entry.text}`.slice(0, 300));
    }
  };
  const send = (method, params = {}) =>
    new Promise((res) => { const id = nextId++; pending.set(id, res); ws.send(JSON.stringify({ id, method, params })); });

  await send("Runtime.enable");
  await send("Log.enable");
  await send("Page.enable");
  const target = /^https?:/.test(indexArg) ? indexArg : pathToFileURL(resolve(indexArg)).href;
  await send("Page.navigate", { url: target });
  await sleep(1500);

  const shot = async (name) => {
    const { data } = await send("Page.captureScreenshot", { format: "png" });
    const path = join(outArg, name);
    writeFileSync(path, Buffer.from(data, "base64"));
    result.screenshots.push(name);
    return createHash("sha1").update(data).digest("hex");
  };
  const KEYS = {
    Enter: [13, "Enter"], " ": [32, "Space"], ArrowLeft: [37, "ArrowLeft"], ArrowUp: [38, "ArrowUp"],
    ArrowRight: [39, "ArrowRight"], ArrowDown: [40, "ArrowDown"],
  };
  const press = async (key, holdMs = 60) => {
    const [code, codeName] = KEYS[key];
    const base = { key, code: codeName, windowsVirtualKeyCode: code, nativeVirtualKeyCode: code };
    await send("Input.dispatchKeyEvent", { type: "keyDown", ...base, text: key === "Enter" ? "\r" : key === " " ? " " : undefined });
    await sleep(holdMs);
    await send("Input.dispatchKeyEvent", { type: "keyUp", ...base });
  };

  const before = await shot("screen_start.png");
  // Click the canvas/page centre too: some games start on click.
  for (const type of ["mousePressed", "mouseReleased"]) {
    await send("Input.dispatchMouseEvent", { type, x: 500, y: 450, button: "left", clickCount: 1 });
  }
  for (const key of ["Enter", " ", "ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp", "ArrowRight", "ArrowDown"]) {
    await press(key, 120);
    await sleep(250);
  }
  await sleep(1200);
  const after = await shot("screen_play.png");
  result.changed = before !== after;
} catch (err) {
  result.error = String(err);
} finally {
  try { ws?.close(); } catch {}
  chrome.kill("SIGKILL");
  await sleep(200);
  rmSync(profile, { recursive: true, force: true });
}
clearTimeout(watchdog);
console.log(JSON.stringify(result));
