import { readActivationSample, type ActivationSample } from "./activationSample";
import { resultFields, resultOutcome } from "./observedEvents";
import type { RunEvent } from "./sessionsApi";
import { RETRACT_EVENT_TYPES } from "./timeline";

export const HISTORY_LIMIT = 256;
type Position = { run: string; seq: number };
type Outcome = "error" | "success" | "rejected" | "result";
type Result = Position & { kind: "result"; outcome: Outcome; tool: string };
type Thought = Position & { kind: "thought"; to: "answer" | "call" };
type Sample = Position & {
  kind: "sample"; model: string | null; tensor: string; layer: number; token: number;
  measured: "ffn" | "moe_router"; indices: number[]; measurement: ActivationSample;
};
type Entry = Sample | Result | Thought | (Position & { kind: "break" });

export type SampleHistory = {
  entries: Entry[];
  thinking: boolean;
  run: string;
  seq: number;
  model: string | null;
};

function append(entries: Entry[], entry: Entry): Entry[] {
  return [...entries.slice(1 - HISTORY_LIMIT), entry];
}

function sampleEntry(position: Position, measurement: ActivationSample, model: string | null): Sample {
  const indices = measurement.sample_kind === "ffn" ? measurement.neurons.map(n => n.index) : measurement.expert_ids;
  return { ...position, kind: "sample", measured: measurement.sample_kind, tensor: measurement.tensor,
    layer: measurement.layer, token: measurement.token_index, model, indices: [...new Set(indices)], measurement };
}

function archivedEntry(raw: unknown): Entry | null {
  if (!raw || typeof raw !== "object") return null;
  const row = raw as Record<string, unknown>;
  if (typeof row.run_id !== "string" || !row.run_id || typeof row.seq !== "number"
    || !Number.isSafeInteger(row.seq) || row.seq < 0) return null;
  const position = { run: row.run_id, seq: row.seq };
  if (row.type === "break") return { ...position, kind: "break" };
  if (row.type === "thought_end" && (row.to === "answer" || row.to === "call")) {
    return { ...position, kind: "thought", to: row.to };
  }
  if (row.type === "tool_result" && row.markers && typeof row.markers === "object") {
    const m = row.markers as Record<string, unknown>;
    const tool = typeof row.tool === "string" ? row.tool : "";
    return { ...position, kind: "result", tool,
      outcome: resultOutcome(m.status, m.error === true, m.exit_code, tool === "bash" && m.pipeline_nonzero === true) };
  }
  const sample = readActivationSample(row);
  return sample && sampleEntry(position, sample, typeof row.model === "string" ? row.model : null);
}

export function readSampleArchive(raw: unknown): Entry[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  return raw.slice(-HISTORY_LIMIT).flatMap(row => {
    const entry = archivedEntry(row);
    if (!entry) return [];
    const key = JSON.stringify([entry.run, entry.seq]);
    if (seen.has(key)) return [];
    seen.add(key);
    return [entry];
  });
}

export function mergeSampleHistory(saved: Entry[], live: SampleHistory | undefined, settled: boolean): Entry[] {
  if (!saved.length) return live?.entries ?? saved;
  if (!live || settled) return saved;
  // The disk snapshot is canonical through its last recorded boundary. A
  // replay may cover only the tail, and seq may restart in the next run.
  const cursor = saved.filter(row => row.run === live.run).at(-1)?.seq ?? -1;
  const tail = live.entries.filter(row => row.run === live.run && row.seq > cursor);
  return tail.length ? [...saved, ...tail].slice(-HISTORY_LIMIT) : saved;
}

/** Called after the stream reducer's replay check. Keep positions, not token text or tensor values. */
export function trackSampleHistory(history: SampleHistory | undefined, ev: RunEvent,
  run: string | null, seq: number | null, sample: ActivationSample | null): SampleHistory | undefined {
  if (!run || seq === null || !Number.isSafeInteger(seq)) {
    // Unsequenced rows cannot provide a boundary. Invalidate an open interval.
    if (!history || history.entries.at(-1)?.kind === "break") return history;
    return { ...history, thinking: false, entries: append(history.entries, { run: history.run, seq: history.seq, kind: "break" }) };
  }
  const sameRun = history?.run === run;
  if (sameRun && seq <= history.seq) return history;
  let entries = history?.entries ?? [];
  let thinking = sameRun && history.thinking;
  let model = sameRun ? history.model : null;
  const position = { run, seq };
  const modelChanged = ev.type === "model_info" && typeof ev.model === "string" && model !== null && ev.model !== model;
  if ((sameRun && seq !== history.seq + 1) || modelChanged || RETRACT_EVENT_TYPES.has(String(ev.type))
      || ev.type === "done" || ev.type === "error" || ev.type === "run_end") {
    entries = append(entries, { ...position, kind: "break" });
    thinking = false;
  }
  if ((ev.type === "run_start" || ev.type === "model_info") && typeof ev.model === "string") model = ev.model;
  if (sample) {
    entries = append(entries, sampleEntry(position, sample, model));
  } else if (ev.type === "tool_result") {
    const tool = typeof ev.name === "string" ? ev.name : "";
    const { kind } = resultFields(typeof ev.result === "string" ? ev.result : "", tool);
    const outcome = kind === "error" || kind === "success" || kind === "rejected" ? kind : "result";
    entries = append(entries, { ...position, kind: "result", tool, outcome });
    thinking = false;
  } else if (ev.type === "thinking" && ev.content) {
    thinking = true;
  } else if (thinking) {
    const toAnswer = ev.type === "delta" && typeof ev.content === "string" && ev.content.trim().length > 0;
    const toCall = ["tool_call_start", "tool_call_delta", "tool_call", "tool_pending"].includes(String(ev.type));
    if (toAnswer || toCall) {
      entries = append(entries, { ...position, kind: "thought", to: toCall ? "call" : "answer" });
      thinking = false;
    }
  }
  return { entries, thinking, model, run, seq };
}

type Pair = { error: number; success: number };
const counts = (): Pair => ({ error: 0, success: 0 });
export type SampleLink = { sample: Sample; nearest?: Thought | Result; result?: Result };

export function summarizeSamples(entries: readonly Entry[]) {
  const links: SampleLink[] = [];
  const outcomes = counts();
  const covered = counts();
  const measuredResults = new Set<Result>();
  const groups = new Map<string, { total: Pair; indices: Map<number, Pair>; sample: Sample }>();
  let nearest: Thought | Result | undefined;
  let result: Result | undefined;
  let run: string | undefined;
  // Walk backwards: the cached boundary is always strictly later than a sample.
  for (let i = entries.length - 1; i >= 0; i--) {
    const entry = entries[i];
    if (entry.run !== run || entry.kind === "break") {
      nearest = undefined;
      result = undefined;
      run = entry.run;
    }
    if (entry.kind === "result") {
      result = nearest = entry;
      if (result.outcome === "error" || result.outcome === "success") outcomes[result.outcome]++;
    } else if (entry.kind === "thought") {
      nearest = entry;
      if (entry.to === "answer") result = undefined;
    } else if (entry.kind === "sample") {
      links.push({ sample: entry, nearest, result });
      if (!entry.indices.length || !result || (result.outcome !== "error" && result.outcome !== "success")) continue;
      const key = JSON.stringify([entry.model, entry.model ? null : entry.run, entry.measured, entry.layer, entry.tensor]);
      const group = groups.get(key) ?? { total: counts(), indices: new Map<number, Pair>(), sample: entry };
      groups.set(key, group);
      group.total[result.outcome]++;
      for (const index of entry.indices) {
        const seen = group.indices.get(index) ?? counts();
        seen[result.outcome]++;
        group.indices.set(index, seen);
      }
      if (!measuredResults.has(result)) {
        covered[result.outcome]++;
        measuredResults.add(result);
      }
    }
  }
  return { links, groups, outcomes, covered };
}
