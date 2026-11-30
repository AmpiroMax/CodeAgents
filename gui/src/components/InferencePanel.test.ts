import { createElement, type ComponentProps } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import { applyRunEvent, initialRunState } from "../lib/runState";
import { contextUsageFromRow } from "../lib/timeline";
import { InferencePanel } from "./InferencePanel";

function render(overrides: Partial<ComponentProps<typeof InferencePanel>> = {}) {
  return renderToStaticMarkup(createElement(InferencePanel, {
    base: "", budget: null, inferenceHistory: { usageHistory: [], inferenceNotices: [] },
    mock: true, model: "sage", pending: false, run: null, running: false,
    selectedModel: "sage", usage: null,
    ...overrides,
  }));
}

it("shows the answering model, token rates and context occupancy", () => {
  const usage = contextUsageFromRow({
    type: "context_usage", prompt_tokens: 4096, completion_tokens: 4096,
    total_tokens: 8192, context_window: 32768, tokens_per_second: 18.25,
    prompt_tokens_per_second: 400, first_token_seconds: 1.25,
  });
  const html = render({ model: "qwen3:32b", selectedModel: "auto", usage });
  expect(html).toContain('aria-label="Инференс"');
  expect(html).toContain('title="qwen3:32b">qwen3:32b');
  expect(html).toContain("<dt>Последняя генерация, ток/с</dt><dd>18.3</dd>");
  expect(html).toContain("<dt>Последнее чтение, ток/с</dt><dd>400.0</dd>");
  expect(html).toContain("<dt>До первого токена, с</dt><dd>1.25</dd>");
  expect(html).toContain('aria-label="Занятость контекста"><span class="input" style="width:12.5%"></span><span class="output" style="width:12.5%">');
  expect(html).not.toContain("События движка");
});

it("shows the slow engine notice alongside occupancy near the context limit", () => {
  const slow = "Generation slowed to 7.1 tok/s (usually ~21 tok/s for qwen3:32b).";
  const html = render({
    model: "qwen3:32b",
    usage: contextUsageFromRow({
      type: "context_usage", prompt_tokens: 28672, completion_tokens: 2048,
      total_tokens: 30720, context_window: 32768, tokens_per_second: 7.1,
    }),
    inferenceHistory: { usageHistory: [], inferenceNotices: [slow] },
  });
  expect(html).toContain("<dt>Последняя генерация, ток/с</dt><dd>7.1</dd>");
  expect(html).toContain("<h3>События движка</h3>");
  expect(html).toContain("Модель замедлилась: 7.1 ток/с вместо обычных ~21.");
  expect(html).toContain('class="input" style="width:87.5%"');
  expect(html).toContain('class="output" style="width:6.25%"');
});

it("shows the estimated input and context window before the first measurement", () => {
  const html = render({
    budget: {
      model: "sage", last_prompt_tokens: 0, estimated_next: 2048,
      context_window: 8192, warn: false, calibration: {},
    },
  });
  const integer = new Intl.NumberFormat("ru");
  expect(html).toContain('class="input" style="width:25%"');
  expect(html).toContain(`<dt>Вход · синий</dt><dd>${integer.format(2048)}</dd>`);
  expect(html).toContain(`<dt>Окно, токены</dt><dd>${integer.format(8192)}</dd>`);
  expect(html).toContain("<dt>Последняя генерация, ток/с</dt><dd>—</dd>");
});

it("labels buffered calls and leaves the next request blank until it has its own measurement", () => {
  const usage = contextUsageFromRow({
    type: "context_usage", first_tool_seconds: 148.375, first_tool_event_only: true,
  });
  expect(render({ usage })).toContain("<dt>До первого события вызова, с</dt><dd>148.375</dd>");
  const waiting = applyRunEvent(initialRunState("fixture"), {
    type: "inference_progress", model: "sage", phase: "waiting", request_started_epoch_ms: 10,
  });
  expect(render({ usage, run: waiting, running: true })).toContain("<dt>До начала вызова инструмента, с</dt><dd>—</dd>");
  const decoding = applyRunEvent(waiting, {
    type: "inference_progress", model: "sage", phase: "decoding", request_started_epoch_ms: 10,
    first_tool_seconds: 60.125,
  });
  expect(render({ usage, run: decoding, running: true })).toContain("<dt>До начала вызова инструмента, с</dt><dd>60.125</dd>");
});
