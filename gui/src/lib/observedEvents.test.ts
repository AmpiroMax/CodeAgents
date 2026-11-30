import { describe, expect, it } from "vitest";
import { readActivationSample, SAMPLE_LIMIT } from "./activationSample";
import type { WireMessage } from "./api";
import { observedTurns } from "./observedEvents";
import { applyRunEvent, initialRunState, settleRun } from "./runState";

const thought = { type: "thinking", thinking: "Посмотрю файл" };
const answer = { type: "text", text: "Готово" };
const call = (id: string) => ({ type: "function_call", function_call: { id, name: "read_file" } });
const message = (role: string, ...content: WireMessage["content"]): WireMessage => ({ role, index: 0, content });
const result = (function_call_id: string, output: string) => ({
  ...message("function", { type: "function", function: output }), function_call_id, name: "read_file",
});

describe("saved observations", () => {
  it("preserves block and result order, including out-of-order replies and unknown outcomes", () => {
    const [turn] = observedTurns([
      message("user", answer), message("assistant", thought, answer, thought, call("a"), call("b")),
      result("b", '{"exit_code":1}'), result("a", '{"status":"ok"}'), message("assistant", call("c")),
    ]);
    expect(turn.events.map((event) => [event.kind, event.linkedStep])).toEqual([
      ["thinking", undefined], ["answer", undefined], ["thinking", undefined], ["call", 7],
      ["call", 6], ["error", 5], ["success", 4], ["call", undefined],
    ]);
    expect([turn.toAnswer, turn.toCall]).toEqual([1, 1]);
  });

  it("keeps ambiguous and orphaned results separate and resets at user boundaries", () => {
    const turns = observedTurns([
      message("assistant", call("a"), call("b")), result("", "unstructured"),
      message("user", answer), result("b", '{"status":"rejected_by_user"}'),
    ]);
    expect(turns.map((turn) => turn.events.map((e) => [e.kind, e.linkedStep]))).toEqual([
      [["call", undefined], ["call", undefined], ["result", undefined]], [["rejected", undefined]],
    ]);
    expect(observedTurns([message("user", answer)])).toEqual([]);
  });

  it.each([
    [0, [1, 0], "result"], [0, [141, 0], "result"], [0, [0, 0], "success"],
    [1, [1, 0], "error"], [0, undefined, "success"],
  ] as const)("keeps the shell exit code %s separate from pipeline stages %j", (exitCode, stages, kind) => {
    const output = JSON.stringify({ exit_code: exitCode, pipeline_exit_codes: stages });
    const [turn] = observedTurns([{ ...result("x", output), name: "bash" }]);
    expect(turn.events[0]).toMatchObject({ kind, exitCode, pipelineCodes: stages });
  });

  it("matches a unique legacy name and retains the recorded error text", () => {
    const [turn] = observedTurns([message("assistant", call("abc")), result("different", '{"error":"missing"}')]);
    expect(turn.events[1]).toMatchObject({ linkedStep: 1, kind: "error", detail: '{"error":"missing"}' });
  });
});

const sample = {
  type: "activation_sample", layer: 0, token_index: 23, tensor: "mlp.down",
  neurons: [{ index: 0, value: -0.0000123456789 }, { index: 15, value: 0 }],
};

describe("activation samples", () => {
  it("accepts signed and zero measurements with or without a phase", () => {
    expect(readActivationSample(sample)).toMatchObject({ sample_kind: "ffn", neurons: sample.neurons, layer: 0 });
    expect(readActivationSample({ ...sample, sample_kind: "ffn" })).toEqual(readActivationSample(sample));
    expect(readActivationSample({ ...sample, phase: "decode" })?.phase).toBe("decode");
  });

  it.each([
    { layer: 0.2 }, { token_index: -1 }, { tensor: "" }, { neurons: {} }, { phase: false },
    { neurons: [{ index: 1, value: Infinity }] }, { neurons: [{ index: -2, value: 1 }] },
    { type: "delta" }, { sample_kind: "attention" },
    { sample_kind: "moe_router", neurons: [] },
    { sample_kind: "moe_router", expert_ids: [1] },
    { sample_kind: "moe_router", neurons: [], expert_ids: [-1] },
    { sample_kind: "moe_router", neurons: [], expert_ids: [0.5] },
  ])("rejects malformed samples %j", (patch) => {
    expect(readActivationSample({ ...sample, ...patch })).toBeNull();
  });

  it("preserves expert slot order and zero IDs alongside FFN measurements in one run", () => {
    const moe = { ...sample, sample_kind: "moe_router", tensor: "ffn_moe_topk-0",
      neurons: [], expert_ids: [17, 0, 4], phase: "decode" };
    const run = applyRunEvent(initialRunState("chat"), { ...sample, run_id: "a", seq: 1 });
    const mixed = applyRunEvent(run, { ...moe, run_id: "a", seq: 2 });
    expect(mixed.activationSamples?.map((s) => s.sample_kind)).toEqual(["ffn", "moe_router"]);
    expect(mixed.activationSamples?.[1]).toEqual({ sample_kind: "moe_router", seq: 2, layer: 0,
      token_index: 23, tensor: "ffn_moe_topk-0", phase: "decode", expert_ids: [17, 0, 4] });
  });

  it("bounds per-run samples, ignores replay, survives settlement and resets for the next run", () => {
    let run = initialRunState("chat");
    for (let i = 1; i <= SAMPLE_LIMIT + 2; ++i) {
      run = applyRunEvent(run, { ...sample, token_index: i, run_id: "a", seq: i });
    }
    expect(run.activationSamples).toHaveLength(SAMPLE_LIMIT);
    expect(run.activationSamples?.[0].token_index).toBe(3);
    expect(applyRunEvent(run, { ...sample, run_id: "a", seq: run.lastSeq })).toBe(run);
    expect(run.items).toEqual([]);
    const settled = settleRun(applyRunEvent(run, { type: "run_end", run_id: "a", seq: run.lastSeq + 1 }));
    expect(settled.activationSamples).toBe(run.activationSamples);
    expect(applyRunEvent(settled, { type: "run_start", run_id: "b", seq: 1 }).activationSamples).toBeUndefined();
  });
});
