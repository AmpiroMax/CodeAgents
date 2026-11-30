import { expect, it } from "vitest";
import { applyRunEvent, initialRunState, settleRun } from "./runState";
import { HISTORY_LIMIT, mergeSampleHistory, readSampleArchive, summarizeSamples } from "./sampleHistory";
import type { RunEvent } from "./sessionsApi";

const thought = { type: "thinking", content: "проверяю" };
const call = { type: "tool_call_start", index: 0, name: "bash" };
const ffn = { type: "activation_sample", tensor: "ffn-2", layer: 2, token_index: 3,
  neurons: [{ index: 0, value: 0 }, { index: 3, value: -1 }] };
const moe = { ...ffn, sample_kind: "moe_router", tensor: "topk-2", neurons: [], expert_ids: [3, 0, 3] };
const result = (value: unknown) => ({ type: "tool_result", name: "bash", result: JSON.stringify(value) });
const fail = result({ exit_code: 2 });
const ok = result({ exit_code: 0 });
function replay(rows: RunEvent[]) {
  const run = rows.reduce((s, ev, i) => applyRunEvent(s, { seq: i + 1, run_id: "a", ...ev }), initialRunState("chat"));
  return summarizeSamples(settleRun(run).sampleHistory?.entries ?? []);
}

it("links each measurement to the next boundary, and counts each outcome and index only once", () => {
  const stats = replay([thought, ffn, call, moe, fail, ok, ffn, ok, moe]);
  expect(stats.links.map((l) => [l.sample.seq, l.nearest?.seq, l.result?.seq])).toEqual([
    [9, undefined, undefined], [7, 8, 8], [4, 5, 5], [2, 3, 5],
  ]);
  expect(stats.outcomes).toEqual({ error: 1, success: 2 });
  expect(stats.covered).toEqual({ error: 1, success: 1 });
  const groups = [...stats.groups.values()];
  expect(groups.find(g => g.sample.measured === "ffn")?.indices.get(0)).toEqual({ error: 1, success: 1 });
  expect(groups.find(g => g.sample.measured === "moe_router")?.indices.get(3)).toEqual({ error: 1, success: 0 });
});

it("keeps denominators per tensor, model and outcome and includes coordinates with zero value", () => {
  const stats = replay([{type:"model_info", model:"A"}, ffn, { ...ffn, neurons:[{ index:9,value:0 }] }, fail,
    {type:"model_info", model:"B"}, ffn, ok]);
  const groups = [...stats.groups.values()];
  expect(groups).toHaveLength(2);
  const a = groups.find(g=>g.sample.model === "A")!;
  expect(a.total).toEqual({error:2,success:0});
  expect(a.indices.get(9)).toEqual({error:1,success:0});
});

it("does not attribute samples across answers, rejected or ambiguous results, missing rows, retries or runs", () => {
  for (const barrier of [
    {type:"retract"}, {type:"done"}, result({status:"rejected_by_user"}),
    result({ exit_code:0, pipeline_exit_codes:[141,0] }), {type:"delta",content:"Ответ"},
  ]) {
    const stats = replay([thought, ffn, barrier, ok]);
    expect(stats.covered.success).toBe(0);
    expect(stats.groups.size).toBe(0);
  }
  expect(replay([ffn, {...fail,seq:10}]).links[0].nearest).toBeUndefined();
  const runs = replay([ffn, {...fail,run_id:"b",seq:1}]);
  expect(runs.covered.error).toBe(0);
  expect(runs.outcomes.error).toBe(1);
});

it("deduplicates replay, bounds the window and never invents a denominator for absent measurements", () => {
  const stats = replay([ffn, fail, {...fail,seq:2}, {type:"run_end"}, {...moe,run_id:"b",seq:1}]);
  expect(stats.links).toHaveLength(2);
  expect(stats.outcomes.error).toBe(1);
  const trimmed = replay([ffn, ...Array.from({length:HISTORY_LIMIT}, () => ok)]);
  expect(trimmed.links).toEqual([]);
  expect(trimmed.covered.success).toBe(0);
  expect(trimmed.outcomes.success).toBe(HISTORY_LIMIT);
});

it("hydrates raw measurements and links once across partial saves, replay and seq restart", () => {
  const first = { ...ffn, run_id:"old", seq:3, model:"m" };
  const oldResult = { type:"tool_result", run_id:"old", seq:7, tool:"bash", markers:{exit_code:1} };
  const saved = readSampleArchive([first, first, { type:"thought_end", to:"call",run_id:"old",seq:4 }, oldResult]);
  const live = [first, { ...ffn, run_id:"new", seq:3 }, { ...ok, run_id:"new", seq:4 }]
    .reduce((state, row) => applyRunEvent(state, row), initialRunState("chat")).sampleHistory;
  const merged = mergeSampleHistory(saved, live, false);
  const stats = summarizeSamples(merged);
  expect(stats.links.map(link => [link.sample.run, link.sample.seq, link.nearest?.seq, link.result?.seq]))
    .toEqual([["new",3,4,4],["old",3,4,7]]);
  expect(stats.covered).toEqual({error:1, success:1});
  expect(mergeSampleHistory(saved, live, true)).toEqual(saved);
  expect(mergeSampleHistory(saved, undefined, true)[0]).toMatchObject({measurement:{neurons:ffn.neurons}});
  const overlap = [first, { ...fail, seq:7, run_id:"old" }, { ...ffn, seq:8, run_id:"old" }]
    .reduce((state,row) => applyRunEvent(state,row), initialRunState("chat")).sampleHistory;
  expect(mergeSampleHistory(saved, overlap, false).map(row=>row.seq)).toEqual([3,4,7,8]);
});
