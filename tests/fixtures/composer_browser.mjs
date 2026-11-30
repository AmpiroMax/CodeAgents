// Run with PLAYWRIGHT_MODULE pointing to the installed Playwright entry point.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const gui = fileURLToPath(new URL("../../gui/", import.meta.url));
const require = createRequire(new URL("../../gui/package.json", import.meta.url));
const { build } = require("esbuild");
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE);
const { outputFiles } = await build({
  stdin: {
    loader: "tsx",
    resolveDir: gui,
    contents: `
      import { useRef, useState } from "react";
      import { createRoot } from "react-dom/client";
      import { Composer } from "./src/components/Composer";
      import "./src/App.css";

      function Fixture() {
        const [input, setInput] = useState("");
        const [width, setWidth] = useState(660);
        const inputRef = useRef(null);
        return <>
          <button onClick={() => setWidth(width === 660 ? 280 : 660)}>Toggle width</button>
          <button onClick={() => setInput("Restored draft\\nSecond line\\nThird line")}>Restore draft</button>
          <div style={{ width }}>
            <Composer input={input} inputRef={inputRef} onInputChange={setInput}
              files={[]} audioClips={[]} error={null} voice={null} voiceNote={null}
              mode="agent" running={false} canSend={input.trim().length > 0}
              onSend={() => setInput("")} />
          </div>
        </>;
      }
      createRoot(document.querySelector("#root")).render(<Fixture />);
    `,
  },
  bundle: true,
  jsx: "automatic",
  outdir: "fixture",
  write: false,
});
const [script, style] = [".js", ".css"].map(extension =>
  outputFiles.find(file => file.path.endsWith(extension)).text
);

const browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE });
try {
  const page = await browser.newPage({ viewport: { width: 720, height: 480 } });
  await page.route("**/*", route => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/") return route.fulfill({
      contentType: "text/html",
      body: '<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="/fixture.css"><div id="root"></div><script src="/fixture.js"></script>',
    });
    if (path === "/fixture.js") return route.fulfill({ contentType: "text/javascript", body: script });
    if (path === "/fixture.css") return route.fulfill({ contentType: "text/css", body: style });
    return route.abort();
  });
  await page.goto("http://127.0.0.1/");
  const input = page.getByRole("textbox", { name: "Message" });
  const composer = page.locator(".composer");
  const height = async () => (await input.boundingBox()).height;
  const lineHeight = await input.evaluate(el => parseFloat(getComputedStyle(el).lineHeight));
  const twoLines = lineHeight * 2;
  const expectHeight = async (expected, label) => {
    const actual = await height();
    assert.ok(Math.abs(actual - expected) <= 0.5, `${label}: expected ${expected}px, got ${actual}px`);
  };
  const screenshot = async name => {
    if (process.argv[2]) await composer.screenshot({ path: resolve(process.argv[2], `${name}.png`) });
  };
  const toggleWidth = async () => {
    await page.getByRole("button", { name: "Toggle width" }).click();
    await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
  };

  await expectHeight(twoLines, "Empty composer");
  await screenshot("empty");
  await page.getByRole("button", { name: "Restore draft" }).click();
  await expectHeight(lineHeight * 3, "Restored draft with newlines");
  await screenshot("draft");
  await input.fill("short");
  await expectHeight(twoLines, "Shortened draft");
  await input.fill("Text wraps as the composer gets narrower. ".repeat(4));
  const wideHeight = await height();
  await toggleWidth();
  assert.ok(await height() > wideHeight + lineHeight, "Narrowing should add wrapped lines");
  await screenshot("wrapped");
  await toggleWidth();
  await expectHeight(wideHeight, "Widening should remove wrapped lines");
  await input.fill("long draft\n".repeat(40));
  await expectHeight(260, "Long draft height cap");
  assert.ok(await input.evaluate(el => el.scrollHeight > el.clientHeight));
  await input.press("Enter");
  assert.equal(await input.inputValue(), "");
  await expectHeight(twoLines, "After send");
  await screenshot("sent");
  await toggleWidth();
  await expectHeight(twoLines, "Empty narrow composer with wrapped placeholder");
  await screenshot("narrow-empty");
  console.log("Composer sizing regression passed.");
} finally {
  await browser.close();
}
