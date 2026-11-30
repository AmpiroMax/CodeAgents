// Run through test_architecture_map_browser.py, which creates a temporary Sessions API.
import assert from "node:assert/strict";
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE);
const url = new URL(process.argv[2]);
assert.equal(url.hostname, "127.0.0.1");
const browser = await chromium.launch({ executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE });
try {
  const page = await browser.newPage({ viewport: { width: 1240, height: 880 } });
  page.setDefaultTimeout(7000);
  const errors = [];
  page.on("pageerror", e => { errors.push(e.message); console.error(e.stack); });
  const requests = [];
  let enabled = false, layer = 0;
  const inkling = { key: "inkling-fixture", name: "inkling-coder-fixture", provider: "llamacpp", locality: "local", role: "coding" };
  const mlx = "inkling-mlx-fixture:latest";
  const unknown = {value:null,kind:"unknown",source:null};
  const runtimeFields = { context:{}, parameters:{total:unknown,active:unknown},
    memory:Object.fromEntries(["total","weights","kv_cache","input","output"].map(k=>[k,unknown])) };
  await page.route("**/*", route => {
    const u = new URL(route.request().url());
    if (u.origin !== url.origin) return route.abort();
    if (u.pathname.endsWith("/activation-capture")) {
      const model = u.searchParams.get("model"), supported = model === "map-fixture";
      const body = route.request().postDataJSON();
      requests.push([route.request().method(),model,body]);
      if (route.request().method() === "PATCH") {
        assert.ok(supported);
        if ("enabled" in body) enabled = body.enabled;
        if ("layer" in body) layer = body.layer ?? 0;
      }
      return route.fulfill({json: {supported, enabled: supported && enabled, effective: supported && enabled,
        reason_code: supported ? null : "runtime_unsupported", effective_layer: layer, default_layer: 0, layer_count: 6,
        gguf_profiles: [{key:"map-fixture",name:"Fixture GGUF",source_model:"ollama-fixture",matches_source_model:model === "ollama-fixture"}] }});
    }
    if (u.pathname === "/models") return route.fulfill({json: {models: [inkling]}});
    if (u.pathname === "/inference/models") return route.fulfill({json: {models: [mlx, "ollama-fixture"]
      .map(name => ({key: name, runtime_model: name, backend: "ollama"}))}});
    if (u.pathname === "/runtime/models") {
      if (u.searchParams.get("model") === inkling.key) return route.fulfill({json: {models: [], selected: {
        ...runtimeFields,
        key: inkling.key, model: inkling.name, architecture: {arch: "inkling2_loop", source: "gguf_header", block_count: 24},
        weight_file: {value: 8192, kind: "exact", source: "GGUF file size"},
      }}});
      if (u.searchParams.get("model") !== "map-fixture") return route.fulfill({json: {models: [], selected: null}});
      const model = { ...runtimeFields, model: "map-fixture", key: "map-fixture", architecture: {
        arch: "fixture-moe", source: "gguf_header", block_count: 6, expert_count: 32,
        expert_used_count: 2, embedding_length: 64, feed_forward_length: 32,
      } };
      return route.fulfill({json: { selected: model, models: [model] }});
    }
    if (/^\/(ui\/|sessions\/stream|projects|chats|health|version|plans)/.test(u.pathname)) return route.continue();
    return route.fulfill({ status: 404, json: { error: "unused fixture endpoint" } });
  });
  await page.goto(url.href, {waitUntil:"domcontentloaded"});
  await page.getByRole("button",{name:"Наблюдения",exact:true}).click();
  await page.getByRole("button",{name:"Активации",exact:true}).click();
  const map = page.locator(".arch-map"), svg = map.locator(".arch-canvas > svg");
  const modelPicker = page.getByRole("combobox", {name:"Модель наблюдений"});
  await modelPicker.selectOption({label: "inkling-coder-fixture"});
  await map.getByText(/inkling2_loop/).waitFor();
  await map.getByText("В этой области пока нет замеров.",{exact:true}).waitFor();
  await map.getByText("Выбранный движок не передаёт активации.", {exact:true}).waitFor();
  await map.getByRole("button", {name:"Выбрать для следующего сообщения"}).click();
  await map.getByText("Выбранный движок не передаёт активации.", {exact:true}).waitFor();
  assert.ok(requests.some(([method,model]) => method === "GET" && model === inkling.key));
  assert.ok(await map.getByRole("button", {name:"Выбрать профиль и включить запись"}).isDisabled());
  await page.getByRole("button", {name:"Статистика",exact:true}).click();
  await page.getByText("8 192 байт", {exact:true}).waitFor();
  await page.getByText("Распределение значений весов недоступно.",{exact:true}).waitFor();
  assert.equal(await page.getByText("ffn-2", {exact:false}).count(), 0);
  await modelPicker.selectOption({label:mlx});
  await page.getByText("Неизвестно", {exact:true}).waitFor();
  assert.equal(await page.getByText("8 192 байт", {exact:true}).count(), 0);
  await page.getByRole("button", {name:"Активации",exact:true}).click();
  await modelPicker.selectOption({label:"ollama-fixture"});
  await map.getByRole("button", {name:"Выбрать для следующего сообщения"}).click();
  const button = name => map.getByRole("button",{name,exact:true});
  const heading = name => map.getByRole("heading",{name,exact:true}).waitFor();
  const dialog = page.locator('[data-pane="observations"]');
  const activate = button("Выбрать профиль и включить запись"), deactivate = button("Выключить запись");
  await activate.waitFor();
  await dialog.screenshot({path:"capture-ollama.png"});
  await activate.click();
  await deactivate.waitFor();
  const layerInput = map.getByRole("spinbutton",{name:"Номер слоя для подробных замеров"});
  await layerInput.fill("3");
  await button("Применить слой").click();
  await page.waitForFunction(() => !Array.from(document.querySelectorAll("button")).some(b => b.textContent === "Применить слой"));
  assert.equal(await layerInput.inputValue(),"3");
  await dialog.screenshot({path:"capture-enabled.png"});
  await map.locator(".arch-facts").getByText("64",{exact:true}).waitFor();
  await map.screenshot({path:"overview.png"});
  const wheelOn = async (target,delta) => {
    await target.hover();
    await page.mouse.wheel(0,delta);
  };
  const node = name => svg.getByRole("button",{name,exact:true});
  await wheelOn(node("Слой 2"),-90);
  await heading("Слой 2");
  await wheelOn(node("FFN · 4 зам."),-90);
  await heading("FFN");
  await map.getByText("Распределение |x| · вся строка (32)",{exact:true}).waitFor();
  await wheelOn(node("Нейрон 19"),-90);
  await heading("Нейрон 19");
  assert.equal(await map.locator(".arch-reading").innerText(),"-2.25");
  const trace = map.getByRole("img",{name:"Активация нейрона по замерам"});
  const xx = await trace.locator("circle").evaluateAll(nodes => nodes.map(n => Number(n.getAttribute("cx"))));
  assert.equal(xx.length,3);
  assert.ok(Math.abs((xx[1]-xx[0])/(xx[2]-xx[1]) - 1/54) < 1e-6);
  assert.equal(await trace.locator("line").count(),1);
  await map.screenshot({path:"neuron.png"});
  await wheelOn(svg,70);
  await heading("FFN");
  const source = map.getByRole("combobox",{name:"Запрос и тензор"});
  await source.selectOption({label:"r_map · ID запроса неизвестен · ffn-2"});
  await map.getByText("Распределение |x| · переданные каналы (1)",{exact:true}).waitFor();
  await wheelOn(svg,70);
  await heading("Слой 2");
  await wheelOn(svg,70);
  await heading("Архитектура модели");

  // Zoom on unoccupied paper around the cursor, then pan without drilling down.
  const box = await svg.boundingBox();
  await page.mouse.move(box.x+4,box.y+4);
  await page.keyboard.down("Control");
  await page.mouse.wheel(0,-100);
  await page.keyboard.up("Control");
  await button("Сбросить масштаб и положение").getByText("182%").waitFor();
  const transform = () => svg.locator("[data-camera]").getAttribute("transform");
  const before = await transform();
  await page.mouse.down();
  await page.mouse.move(box.x+70,box.y+30,{steps:4});
  await page.mouse.up();
  assert.notEqual(await transform(),before);
  await heading("Архитектура модели");
  await button("Сбросить масштаб и положение").click();
  await node("Слой 2").focus();
  await page.keyboard.press("Enter");
  await heading("Слой 2");
  await node("Эксперты MoE · 1 зам.").click();
  assert.deepEqual(await map.locator("tbody tr td:last-child").allTextContents(),["17","0"]);
  await map.screenshot({path:"experts.png"});
  await node("Эксперт 0").click();
  await map.getByText("Выбран",{exact:true}).waitFor();
  await svg.focus();
  await page.keyboard.press("Backspace");
  await heading("Эксперты MoE");
  await button("Модель").click();
  await map.getByLabel("Показать индексы").selectOption("all");
  await node("Слой 0").click();
  await map.getByText("В этой области пока нет замеров.",{exact:true}).waitFor();
  await page.setViewportSize({width:390,height:760});
  const width = await map.evaluate(el => [el.clientWidth, el.scrollWidth]);
  assert.ok(width[1] <= width[0]+1, `overflow: ${width}`);
  await map.screenshot({path:"narrow.png"});
  await page.setViewportSize({width:1240,height:880});
  await deactivate.click();
  await activate.waitFor();
  assert.ok(requests.some(([method,model,body]) => method === "PATCH" && model === "map-fixture" && body.enabled === false));
  const supported = new URL(url);
  supported.searchParams.set("chat",process.argv[3]);
  await page.goto(supported.href,{waitUntil:"domcontentloaded"});
  await dialog.waitFor();
  await page.getByRole("button",{name:"Активации",exact:true}).click();
  await button("Включить запись активаций").waitFor();
  await dialog.screenshot({path:"capture-supported-off.png"});
  await button("Включить запись активаций").click();
  await deactivate.waitFor();
  await map.getByText("В этой области пока нет замеров.",{exact:true}).waitFor();
  await page.getByRole("textbox", {name:"Message", exact:true}).fill("Emit a synthetic measurement");
  const accepted = page.waitForResponse(response =>
    new URL(response.url()).pathname === "/chats/" + process.argv[3] + "/messages"
      && response.request().method() === "POST");
  await page.getByRole("button", {name:"Send", exact:true}).click();
  const response = await accepted;
  assert.equal(response.status(),202);
  assert.equal(response.request().postDataJSON().model, "map-fixture");
  await map.locator(".arch-metric b").getByText("1",{exact:true}).waitFor();
  await node("Слой 2").click();
  await node("FFN · 1 зам.").click();
  await node("Нейрон 19").click();
  assert.equal(await map.locator(".arch-reading").innerText(),"-7.125");
  assert.deepEqual(errors,[]);
} finally { await browser.close(); }
