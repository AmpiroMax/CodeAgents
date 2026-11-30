import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import { applyRunEvent, initialRunState, type ChatRunState } from "../lib/runState";
import { contextUsageFromRow } from "../lib/timeline";
import { InferencePanel } from "./InferencePanel";

it("labels buffered calls and leaves the next request blank until it has its own measurement", () => {
  const usage = contextUsageFromRow({
    type: "context_usage", first_tool_seconds: 148.375, first_tool_event_only: true,
  });
  function render(run?: ChatRunState) {
    return renderToStaticMarkup(createElement(InferencePanel, {
      base: "", budget: null, inferenceHistory: { usageHistory: [], inferenceNotices: [] },
      mock: true, model: "sage", pending: false,
      run, running: !!run, selectedModel: "sage", usage,
    }));
  }
  expect(render()).toContain("<dt>До первого события вызова, с</dt><dd>148.375</dd>");
  const waiting = applyRunEvent(initialRunState("fixture"), {
    type: "inference_progress", model: "sage", phase: "waiting", request_started_epoch_ms: 10,
  });
  expect(render(waiting)).toContain("<dt>До начала вызова инструмента, с</dt><dd>—</dd>");
  const decoding = applyRunEvent(waiting, {
    type: "inference_progress", model: "sage", phase: "decoding", request_started_epoch_ms: 10,
    first_tool_seconds: 60.125,
  });
  expect(render(decoding)).toContain("<dt>До начала вызова инструмента, с</dt><dd>60.125</dd>");
});
