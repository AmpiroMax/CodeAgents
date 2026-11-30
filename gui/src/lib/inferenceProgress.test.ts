import { expect, it } from "vitest";
import { applyRunEvent, initialRunState } from "./runState";
import { rollingSpeed } from "./inferenceProgress";
import { prepareInferenceHistory, readInferenceHistory } from "./inferenceHistory";
import { contextUsageFromRow } from "./timeline";

it("uses processed prompt tokens rather than total or cached prompt tokens", () => {
  let run = initialRunState("chat");
  run = applyRunEvent(run, { type: "run_start", run_id: "test", model: "chosen", seq: 1 });
  run = applyRunEvent(run, {
    type: "inference_progress", run_id: "test", model: "actual", phase: "waiting",
    request_started_epoch_ms: 15409, seq: 2,
  });
  expect(run.progress?.startedAt).toBe(15409);
  run = applyRunEvent(run, {
    type: "context_usage", run_id: "test", seq: 3, prompt_tokens: 200,
    prompt_processed_tokens: 40, cached_prompt_tokens: 160, prompt_tokens_per_second: 20,
    completion_tokens: 150, tokens_per_second: 30,
  });
  expect(rollingSpeed(run.usageHistory ?? [], "actual", 100, "input")).toBeNull();
  expect(rollingSpeed(run.usageHistory ?? [], "actual", 100, "output")).toBe(30);
  expect(run.usage?.cached_prompt_tokens).toBe(160);
});

it("puts context notices in the inference panel and keeps ordinary notices in chat", () => {
  const started = applyRunEvent(initialRunState("chat"), {
    type: "run_start", run_id: "test", seq: 1,
  });
  const contextual = applyRunEvent(started, {
    type: "notice", run_id: "test", seq: 2, message: "context cap hit", category: "inference",
  });
  expect(contextual.inferenceNoticeRows?.map(({ message }) => message)).toEqual(["context cap hit"]);
  expect(contextual.items).toEqual(started.items);
  const ordinary = applyRunEvent(contextual, {
    type: "notice", run_id: "test", seq: 3, message: "Workspace changed.",
  });
  expect(ordinary.items.at(-1)).toMatchObject({ kind: "notice", message: "Workspace changed." });
});

it("keeps wire tool names through decode and usage, and clears them for the next request", () => {
  const names = ["read_file", "discover_tools"];
  const base = { type: "inference_progress", model: "qwen", request_started_epoch_ms: 42 };
  let run = applyRunEvent(initialRunState("fixture"), { ...base, phase: "waiting", tool_schema_names: names });
  run = applyRunEvent(run, { ...base, phase: "decoding" });
  expect(run.progress?.toolSchemaNames).toEqual(names);
  run = applyRunEvent(run, { type: "context_usage", prompt_breakdown: { tool_schemas: 265 } });
  expect(run.usage?.tool_schema_names).toEqual(names);
  const restored = readInferenceHistory({ last_run: { usage: run.usage } });
  expect(restored.usageHistory[0]?.usage.tool_schema_names).toEqual(names);
  run = applyRunEvent(run, { ...base, phase: "waiting" });
  expect(run.progress?.toolSchemaNames).toBeUndefined();
  run = applyRunEvent(run, { type: "context_usage", prompt_breakdown: { tool_schemas: 90 } });
  expect(run.usage?.tool_schema_names).toBeUndefined();
});

it("keeps first tool timing through live progress and history, scoped to one request", () => {
  const base = { type: "inference_progress", model: "sage", request_started_epoch_ms: 42 };
  const timing = { first_tool_seconds: 132.125, first_tool_event_only: true };
  let run = applyRunEvent(initialRunState("fixture"), { ...base, phase: "decoding", ...timing });
  expect(run.progress).toMatchObject(timing);
  run = applyRunEvent(run, { type: "context_usage", run_id: "r_x", seq: 3, ...timing });
  expect(run.usage).toMatchObject(timing);
  const restored = readInferenceHistory({
    inference_history: { usage: [{ run_id: "r_x", seq: 3, usage: timing }] },
  });
  expect(restored.usageHistory[0]?.usage).toMatchObject(timing);
  run = applyRunEvent(run, { ...base, phase: "waiting", request_started_epoch_ms: 135000 });
  expect(run.progress?.first_tool_seconds).toBeUndefined();
  expect(run.progress?.first_tool_event_only).toBeUndefined();
  for (const first_tool_seconds of [undefined, null, Infinity, -1, "0"]) {
    const usage = contextUsageFromRow({ type: "context_usage", first_tool_seconds, first_tool_event_only: true });
    expect(usage).not.toHaveProperty("first_tool_seconds");
    expect(usage).not.toHaveProperty("first_tool_event_only");
  }
});

it("reuses unchanged history while reconciling an overlapping run", () => {
  const stored = {
    inference_history: {
      usage: [{ run_id: "r", seq: 2, model: "saved", usage: { completion_tokens: 4 } }],
      notices: [{ run_id: "r", seq: 3, message: "saved notice" }],
    },
  };
  const read = prepareInferenceHistory(stored);
  const run = applyRunEvent(initialRunState("fixture"), {
    type: "context_usage", run_id: "r", seq: 2, completion_tokens: 8,
  });
  const first = read(run.usageHistory);
  expect(first.usageHistory).toMatchObject([{ model: "saved", usage: { completion_tokens: 4 } }]);

  const next = read(run.usageHistory, [
    { runId: "r", seq: 3, message: "overlapping notice" },
    { runId: "new", seq: 1, message: "after restart" },
  ]);
  expect(next.usageHistory).toBe(first.usageHistory);
  expect(next.inferenceNotices).toEqual(["saved notice", "after restart"]);
});
