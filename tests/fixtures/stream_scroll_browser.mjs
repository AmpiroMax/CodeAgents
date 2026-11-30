import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE);
const url = new URL(process.argv[2]);
assert.equal(url.hostname, "127.0.0.1");
const browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE });
try {
  const page = await browser.newPage({viewport: {width: 1250, height: 720}});
  page.setDefaultTimeout(8000);
  await page.route("**/*", route => {
    const target = new URL(route.request().url());
    if (target.origin !== url.origin) return route.abort();
    if (/^\/(ui\/|sessions\/stream|projects|chats|health|version|plans)/.test(target.pathname)) return route.continue();
    return route.fulfill({status: 404, json: {}});
  });
  await page.goto(url.href, {waitUntil:"domcontentloaded"});
  const input = page.locator("textarea").first();
  await input.fill("Stream a fixture");
  await input.press("Enter");
  const timeline = page.locator(".timeline");
  const readTop = el => el.evaluate(n => n.scrollTop);
  async function bottom(el) {
    await el.evaluate(n => { n.scrollTop = n.scrollHeight; });
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  }
  async function easeUp(el) {
    await bottom(el);
    const before = await readTop(el);
    const box = await el.boundingBox();
    await page.mouse.move(box.x + 24, box.y + box.height / 2);
    await page.mouse.wheel(0, -7);
    await page.waitForFunction(([node, y]) => node.scrollTop < y - 1, [await el.elementHandle(), before]);
    return readTop(el);
  }
  await page.waitForFunction(() => document.querySelector(".timeline").scrollHeight > 1500);
  const parked = await easeUp(timeline);
  const next = i => writeFile(String(i), "");
  await next(1);
  await page.getByText("New thought.", {exact:true}).first().waitFor();
  assert.ok(Math.abs(await readTop(timeline) - parked) < 2, "One small wheel gesture must detach during reasoning");
  await next(2);
  await page.getByText("Streaming answer.", {exact:true}).first().waitFor();
  assert.ok(Math.abs(await readTop(timeline) - parked) < 2, "Answer deltas must not repin the chat");
  await next(3);
  await page.locator(".tool-card").last().waitFor();
  assert.ok(Math.abs(await readTop(timeline) - parked) < 2, "Starting a tool call must not repin the chat");
  await bottom(timeline);
  await next(4);
  const preview = page.locator(".tool-live-source");
  await preview.waitFor();
  await page.waitForFunction(el => el.scrollHeight - el.clientHeight - el.scrollTop <= 2, await timeline.elementHandle());
  const inner = await easeUp(preview);
  await next(5);
  await page.waitForFunction(el => el.textContent.includes("echo world"), await preview.elementHandle());
  assert.ok(Math.abs(await readTop(preview) - inner) < 2, "Tool arguments must respect the same gesture");
  await bottom(preview);
  await next(6);
  await page.waitForFunction(el => el.textContent.includes("echo end"), await preview.elementHandle());
  await page.waitForFunction(el => el.scrollHeight - el.clientHeight - el.scrollTop <= 2, await preview.elementHandle());
  await next(7);
} finally {
  await browser.close();
}
