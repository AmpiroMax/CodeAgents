import assert from "node:assert/strict";

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE);
const url = new URL(process.argv[2]);
const mockReply = process.argv[3];
assert.equal(url.hostname, "127.0.0.1");
const browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE });

try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 896 } });
  page.setDefaultTimeout(8000);
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.addInitScript(() => {
    if (window.top !== window) return;
    const key = "codeagents.dockArrangement";
    if (!localStorage.getItem(key)) {
      localStorage.setItem(key, JSON.stringify({
        left: ["projects"], right: ["plan", "inference", "preview"],
      }));
    }
  });
  await page.route("**/*", (route) => {
    const request = route.request();
    const target = new URL(request.url());
    if (target.origin !== url.origin) return route.abort();
    const read = request.method() === "GET" &&
      /^\/(ui\/|sessions\/stream$|projects(?:\/|$)|chats(?:\/|$)|health$|version$|plans(?:\/|$)|preview\/)/.test(target.pathname);
    const send = request.method() === "POST" && target.pathname === `/chats/${url.searchParams.get("chat")}/messages`;
    if (read || send) return route.continue();
    return route.fulfill({ status: 404, json: { error: "unused fixture endpoint" } });
  });

  const dock = (id) => page.locator(`[data-pane="${id}"]`);
  const chat = dock("chat");
  const plan = dock("plan");
  const projects = dock("projects");
  const inference = dock("inference");
  const preview = dock("preview");
  const observations = dock("observations");
  const transcript = chat.locator(".timeline");
  const message = chat.getByRole("textbox", { name: "Message" });
  const dropPreview = page.locator(".dock-drop-preview");
  const regions = page.locator(".dock-drop-region[data-anchor]");
  const visiblePanes = page.locator(".dock-layout [data-pane]:visible");
  const sides = ["x", "y", "width", "height"];

  async function box(locator) {
    await locator.waitFor();
    const rect = await locator.boundingBox();
    assert.ok(rect && rect.width > 0 && rect.height > 0, `Missing rectangle for ${locator}`);
    return rect;
  }

  function near(actual, expected, tolerance, context) {
    assert.ok(Math.abs(actual - expected) <= tolerance, `${context}: ${actual} vs ${expected}`);
  }

  function sameBox(actual, expected, context) {
    for (const property of sides) near(actual[property], expected[property], 2, `${context} ${property}`);
  }

  async function adjacent(pane, anchor, edge) {
    const a = await box(pane);
    const b = await box(anchor);
    const horizontal = edge === "left" || edge === "right";
    const start = horizontal ? "x" : "y";
    const size = horizontal ? "width" : "height";
    const across = horizontal ? "y" : "x";
    const extent = horizontal ? "height" : "width";
    const [before, after] = (edge === "left" || edge === "top") ? [a, b] : [b, a];
    const gap = after[start] - before[start] - before[size];
    assert.ok(gap >= -2 && gap <= 12, `Expected adjacent panes at ${edge} (gap ${gap})`);
    const overlap = Math.min(a[across] + a[extent], b[across] + b[extent]) - Math.max(a[across], b[across]);
    assert.ok(overlap >= Math.min(a[extent], b[extent]) - 2, `Expected aligned panes at ${edge}`);
  }

  async function startDrag(pane) {
    const grip = await box(pane.locator(".dock-grip"));
    const x = grip.x + Math.min(12, grip.width / 2);
    const y = grip.y + grip.height / 2;
    const covering = await pane.locator(".dock-grip").evaluate((el, point) => {
      const hit = document.elementFromPoint(point.x, point.y);
      return el.contains(hit) ? null : hit?.outerHTML.slice(0, 300) ?? "outside viewport";
    }, { x, y });
    assert.equal(covering, null, `Drag grip must receive pointer input: ${pane}`);
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x + 22, y, { steps: 5 });
    await regions.first().waitFor();
  }

  async function hoverDestination(anchor, edge, title) {
    const rect = await box(page.locator(`.dock-drop-region[data-anchor="${anchor}"]`));
    const nearX = Math.min(8, rect.width * 0.12);
    const nearY = Math.min(8, rect.height * 0.12);
    const x = rect.x + (edge === "left" ? nearX : edge === "right" ? rect.width - nearX : rect.width / 2);
    const y = rect.y + (edge === "top" ? nearY : edge === "bottom" ? rect.height - nearY : rect.height / 2);
    await page.mouse.move(x, y, { steps: 9 });
    if (title) await dropPreview.getByText(title, { exact: true }).waitFor();
    const predicted = await box(dropPreview);
    const painted = await dropPreview.evaluate(el => {
      const style = getComputedStyle(el);
      return Number(style.opacity) > 0 && style.visibility === "visible" &&
        (style.backgroundColor !== "rgba(0, 0, 0, 0)" || style.backgroundImage !== "none" ||
          style.outlineStyle !== "none" || Number.parseFloat(style.borderTopWidth) > 0 ||
          style.boxShadow !== "none");
    });
    assert.ok(painted, "The destination preview must be visibly highlighted");
    return predicted;
  }

  async function drag(pane, anchor, edge, title, screenshot) {
    await startDrag(pane);
    const predicted = await hoverDestination(anchor, edge, title);
    if (screenshot) await page.screenshot({ path: screenshot });
    await page.mouse.up();
    await dropPreview.waitFor({ state: "hidden" });
    sameBox(await box(pane), predicted, `Preview of ${title}`);
    await adjacent(pane, dock(anchor), edge);
  }

  async function visibleStep() {
    for (const row of [plan.locator("summary"), plan.locator("li").first()]) {
      assert.ok(await row.evaluate((el) => {
        const rect = el.getBoundingClientRect();
        return el.contains(document.elementFromPoint(rect.left + 12, rect.top + 8));
      }), "Plan heading and first step must be readable without auto-scrolling");
    }
  }

  // Find a split handle from the shared boundary geometry, independent of pane order in the DOM.
  async function separatorBetween(first, second, orientation) {
    const a = await box(first);
    const b = await box(second);
    const xAxis = orientation === "vertical";
    const axis = xAxis ? "x" : "y";
    const extent = xAxis ? "width" : "height";
    const across = xAxis ? "y" : "x";
    const acrossExtent = xAxis ? "height" : "width";
    const boundary = (a[axis] + a[extent] + b[axis]) / 2;
    const lo = Math.max(a[across], b[across]);
    const hi = Math.min(a[across] + a[acrossExtent], b[across] + b[acrossExtent]);
    const handles = page.locator(`.dock-resize[role="separator"][aria-orientation="${orientation}"]`);
    for (const handle of await handles.all()) {
      const r = await handle.boundingBox();
      if (!r) continue;
      const shared = Math.min(hi, r[across] + r[acrossExtent]) - Math.max(lo, r[across]);
      if (shared > (hi - lo) * 0.5 && Math.abs(r[axis] + r[extent] / 2 - boundary) <= 9) return handle;
    }
    assert.fail(`Missing ${orientation} separator at shared boundary ${boundary}`);
  }

  async function resize(first, second, orientation) {
    const horizontalMotion = orientation === "vertical";
    const extent = horizontalMotion ? "width" : "height";
    const handle = await separatorBetween(first, second, orientation);
    const rect = await box(handle);
    const a = await box(first);
    const b = await box(second);
    const delta = a[extent] >= b[extent] ? -48 : 48;
    const x = rect.x + rect.width / 2;
    const y = rect.y + rect.height / 2;
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x + (horizontalMotion ? delta : 0), y + (horizontalMotion ? 0 : delta), { steps: 10 });
    await page.mouse.up();
    const afterA = await box(first);
    const afterB = await box(second);
    assert.ok(Math.abs(afterA[extent] - a[extent]) > 12, `${orientation} pointer resize must move the boundary`);
    near(afterA[extent] - a[extent], b[extent] - afterB[extent], 2, `${orientation} complementary resize`);
  }

  async function assertReloadKeeps(first, second, context) {
    const before = await Promise.all([box(first), box(second)]);
    await page.reload({ waitUntil: "domcontentloaded" });
    await plan.locator("li").first().waitFor();
    sameBox(await box(first), before[0], `${context} first pane after reload`);
    sameBox(await box(second), before[1], `${context} second pane after reload`);
  }

  const scrollTop = (locator) => locator.evaluate(el => el.scrollTop);
  const previewHeading = page.frameLocator(".preview-frame").getByRole("heading", { name: "Isolated workspace preview" });
  const movePlan = plan.getByRole("button", { name: "Move Рабочие шаги", exact: true });

  await page.goto(url.href, { waitUntil: "domcontentloaded" });
  await plan.locator("li").first().waitFor();
  await projects.waitFor();
  await inference.waitFor();
  await page.waitForFunction(() => document.querySelector(".timeline")?.scrollHeight > 10000);
  assert.equal(await plan.locator("li").count(), 6);
  assert.equal(await chat.locator(".plan-banner").count(), 0);
  await visibleStep();
  assert.equal(await message.inputValue(), "");
  await page.screenshot({ path: "dock-empty-composer.png" });

  await transcript.evaluate((el) => { el.scrollTop = 250; });
  const initialTranscriptScroll = await scrollTop(transcript);
  const planContent = plan.locator(".dock-pane-content");
  await planContent.hover();
  await page.mouse.wheel(0, 500);
  await page.waitForFunction((el) => el.scrollTop > 0, await planContent.elementHandle());
  assert.equal(await scrollTop(transcript), initialTranscriptScroll);
  await planContent.evaluate((el) => { el.scrollTop = 0; });
  const inferenceContent = inference.locator(".dock-pane-content");
  await inferenceContent.focus();
  await page.keyboard.press("PageDown");
  await page.waitForFunction((el) => el.scrollTop > 0, await inferenceContent.elementHandle());
  assert.equal(await scrollTop(planContent), 0);
  assert.equal(await scrollTop(transcript), initialTranscriptScroll);

  const draft = "Keep this unsent draft while arranging panes.";
  await message.fill(draft);
  await transcript.evaluate((el) => { el.dataset.preserved = "true"; });
  await drag(plan, "chat", "bottom", "Below Chat", "dock-live-preview.png");
  const beforeChatDrag = await box(chat);
  await drag(chat, "plan", "right", "Right of Рабочие шаги");
  const movedChat = await box(chat);
  assert.ok(sides.some(property => Math.abs(beforeChatDrag[property] - movedChat[property]) > 12),
    "Dragging Chat must change its rectangle");
  assert.equal(await message.inputValue(), draft);
  assert.equal(await transcript.getAttribute("data-preserved"), "true");
  await resize(plan, chat, "vertical");
  assert.equal(await message.inputValue(), draft);
  await assertReloadKeeps(plan, chat, "Vertical separator");

  await drag(plan, "chat", "top", "Above Chat");
  await resize(plan, chat, "horizontal");

  const verticalStack = await separatorBetween(plan, chat, "horizontal");
  const beforeKey = (await box(plan)).height;
  await verticalStack.focus();
  await page.keyboard.press("ArrowDown");
  assert.ok((await box(plan)).height > beforeKey + 1, "ArrowDown must move the horizontal separator down");
  assert.ok(await verticalStack.evaluate(el => el === document.activeElement), "Resize handle retained focus");
  await assertReloadKeeps(plan, chat, "Horizontal separator");

  await movePlan.focus();
  await page.keyboard.press("Enter");
  const moveLeft = plan.getByRole("button", { name: "Left of Chat", exact: true });
  await moveLeft.waitFor();
  for (let i = 0; i < 8 && !(await moveLeft.evaluate(el => el === document.activeElement)); i++) {
    await page.keyboard.press("Tab");
  }
  assert.ok(await moveLeft.evaluate(el => el === document.activeElement), "The keyboard reached the move destination");
  await page.keyboard.press("Enter");
  await adjacent(plan, chat, "left");
  assert.ok(await movePlan.evaluate(el => el === document.activeElement), "Move control retained focus");

  const horizontalRow = await separatorBetween(plan, chat, "vertical");
  const beforeArrow = (await box(plan)).width;
  await horizontalRow.focus();
  await page.keyboard.press("ArrowRight");
  assert.ok((await box(plan)).width > beforeArrow + 1, "ArrowRight must move the vertical separator right");

  await page.getByRole("button", { name: "Preview page", exact: true }).click();
  await previewHeading.waitFor();
  await previewHeading.evaluate((el) => { el.dataset.previewState = "kept"; });
  await drag(preview, "chat", "bottom", "Below Chat");
  assert.equal(await previewHeading.getAttribute("data-preview-state"), "kept");

  async function closePane(pane, label) {
    const close = pane.locator(".dock-pane-header .dock-move + button.dock-close");
    assert.equal(await close.getAttribute("aria-label"), label);
    await close.click();
    await pane.waitFor({ state: "hidden" });
  }
  await closePane(preview, "Close preview");
  await page.reload({ waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "Preview page", exact: true }).click();
  await previewHeading.waitFor();
  await adjacent(preview, chat, "bottom");

  await closePane(plan, "Скрыть рабочие шаги");
  await page.getByRole("button", { name: "Рабочие шаги", exact: true }).click();
  await plan.getByText("Game checklist").waitFor();
  await closePane(inference, "Скрыть панель инференса");
  await page.getByRole("button", { name: "Инференс", exact: true }).click();
  await inference.waitFor();
  await closePane(projects, "Hide sidebar");
  await page.getByRole("button", { name: "Show sidebar" }).click();
  await projects.waitFor();

  const toggleObservations = page.getByRole("button", { name: "Наблюдения", exact: true });
  await toggleObservations.click();
  await drag(observations, "chat", "top", "Above Chat");
  await closePane(observations, "Закрыть наблюдения");
  await toggleObservations.click();
  await adjacent(observations, chat, "top");
  await toggleObservations.click();

  await page.getByRole("button", { name: "Search and commands" }).click();
  const palette = page.getByRole("dialog", { name: "Command palette" });
  await palette.getByRole("option", { name: /^Plans\b/ }).click();
  await palette.getByRole("option", { name: /^Active\b/ }).click();
  await palette.getByRole("option", { name: /^Game checklist\b/ }).click();
  const viewer = page.getByRole("dialog", { name: "Game checklist" });
  await viewer.waitFor();
  await viewer.getByRole("button", { name: "Закрыть" }).click();
  await viewer.waitFor({ state: "hidden" });

  await page.getByRole("radio", { name: "Plan" }).click();
  await plan.getByText("Formal game plan").waitFor();
  await page.getByRole("radio", { name: "Agent" }).click();
  await plan.getByText("Game checklist").waitFor();

  const desktop = await box(chat);
  const desktopPanes = await visiblePanes.evaluateAll(panes => panes.map(pane => pane.dataset.pane).sort());
  await page.setViewportSize({ width: 560, height: 720 });
  const panePicker = page.locator(".dock-compact-picker").getByRole("combobox");
  await panePicker.selectOption("plan");
  await compact(plan);
  await visibleStep();
  await panePicker.selectOption("inference");
  await compact(inference);
  await plan.waitFor({ state: "hidden" });

  await message.fill("Reply using the scripted test model.");
  await message.press("Enter");
  await transcript.getByText(mockReply, { exact: true }).waitFor();

  await page.setViewportSize({ width: 1440, height: 896 });
  await panePicker.waitFor({ state: "hidden" });
  assert.deepEqual(await visiblePanes.evaluateAll(panes => panes.map(pane => pane.dataset.pane).sort()),
    desktopPanes, "Desktop must restore the same visible panes");
  sameBox(await box(chat), desktop, "Desktop layout after leaving compact view");

  const storedArrangement = () => page.evaluate(() => localStorage.getItem("codeagents.dockArrangement"));
  const beforeCancel = await box(plan);
  const stored = await storedArrangement();
  await startDrag(plan);
  await hoverDestination("chat", "top", "Above Chat");
  await page.keyboard.press("Escape");
  await page.mouse.up();
  await regions.first().waitFor({ state: "hidden" });
  await dropPreview.waitFor({ state: "hidden" });
  sameBox(await box(plan), beforeCancel, "Cancelled drag");
  assert.equal(await storedArrangement(), stored);
  assert.equal(await page.getByText("Exit?", { exact: true }).isVisible(), false,
    "Escape during a drag must not open the app's Exit palette");
  assert.deepEqual(errors, []);

  async function compact(selected) {
    const a = await box(chat);
    const b = await box(selected);
    assert.equal(await visiblePanes.count(), 2, "Compact mode must show exactly two panes");
    near(a.x, b.x, 2, "Compact panes share the left edge");
    near(a.width, b.width, 2, "Compact panes share the width");
    assert.ok(a.y + a.height <= b.y + 2 || b.y + b.height <= a.y + 2,
      "Compact panes are stacked vertically with no overlap");
  }
} finally {
  await browser.close();
}
