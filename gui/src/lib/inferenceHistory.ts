import type { UsageSample } from "./inferenceProgress";
import { contextUsageFromRow } from "./timeline";

// Match the retention limits in the server's chat persistence.
export const INFERENCE_USAGE_LIMIT = 512;
export const INFERENCE_NOTICE_LIMIT = 32;
export const INFERENCE_NOTICE_LENGTH = 512;

type EventIdentity = { runId: string | null; seq: number | null };
export type UsageHistoryRow = UsageSample & EventIdentity;
export type InferenceNoticeRow = EventIdentity & { message: string };

export type InferenceHistory = {
  usageHistory: UsageSample[];
  inferenceNotices: string[];
};

function record(value: unknown): Record<string, unknown> | null {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    return value as Record<string, unknown>;
  }
  return null;
}

function string(value: unknown): string | null {
  return typeof value === "string" && value ? value : null;
}

function rows<T>(
  value: unknown,
  limit: number,
  parse: (row: Record<string, unknown>, seq: number) => T | null,
): T[] {
  if (!Array.isArray(value)) return [];
  return value.slice(-limit).flatMap((value) => {
    const row = record(value);
    if (!row || typeof row.seq !== "number" || !Number.isSafeInteger(row.seq) || row.seq < 0) return [];
    const parsed = parse(row, row.seq);
    return parsed === null ? [] : [parsed];
  });
}

function usageRow(row: Record<string, unknown>, seq: number): UsageHistoryRow | null {
  const raw = record(row.usage);
  const usage = raw && contextUsageFromRow({ ...raw, type: "context_usage" });
  return usage ? { runId: string(row.run_id), seq, model: string(row.model), usage } : null;
}

function groupByRun<T extends EventIdentity>(rows: readonly T[]): Map<string | null, T[]> {
  const groups = new Map<string | null, T[]>();
  for (const row of rows) {
    const group = groups.get(row.runId);
    if (group) group.push(row);
    else groups.set(row.runId, [row]);
  }
  return groups;
}

export function appendInferenceRow<T extends EventIdentity>(
  rows: T[] | undefined, row: T, limit: number,
): T[] {
  if (!rows) return [row];
  if (row.seq !== null && rows.some((previous) => (
    previous.runId === row.runId && previous.seq === row.seq
  ))) return rows;
  return [...rows, row].slice(-limit);
}

function mergeRows<T extends EventIdentity>(saved: T[], live: readonly T[], limit: number): T[] {
  if (!live.length) return saved;
  const groups = groupByRun(saved);
  const liveGroups = groupByRun(live);
  const order = [...groups.keys()];
  let insertBefore = order.length;
  // Use shared run IDs as anchors. Sequence numbers only order rows within
  // a run because they restart at zero with the server process.
  for (const [runId, liveRows] of [...liveGroups].reverse()) {
    const savedRows = groups.get(runId);
    if (!savedRows) {
      order.splice(insertBefore, 0, runId);
      groups.set(runId, liveRows);
      continue;
    }
    insertBefore = order.indexOf(runId);
    const bySeq = new Map<number, T>();
    const unsequenced: T[] = [];
    // A synthetic legacy sample (seq 0) is replaced by the replay of its run.
    // Where the streams overlap, the server has the canonical model and fields.
    for (const row of [...liveRows, ...savedRows]) {
      if (row.seq === null) unsequenced.push(row);
      else if (row.seq !== 0 || !runId) bySeq.set(row.seq, row);
    }
    const sequenced = [...bySeq].sort(([a], [b]) => a - b).map(([, row]) => row);
    groups.set(runId, [...sequenced, ...unsequenced]);
  }
  return order.flatMap((runId) => groups.get(runId)!).slice(-limit);
}

export function readInferenceHistory(
  meta: Record<string, unknown> | null | undefined,
  liveUsage: readonly UsageHistoryRow[] = [],
  liveNotices: readonly InferenceNoticeRow[] = [],
): InferenceHistory {
  const saved = record(meta?.inference_history);
  const usage = rows(saved?.usage, INFERENCE_USAGE_LIMIT, usageRow);
  const notices = rows(saved?.notices, INFERENCE_NOTICE_LIMIT, (row, seq) => {
    const message = string(row.message);
    return message ? { runId: string(row.run_id), seq, message } : null;
  });
  if (!usage.length) {
    const lastRun = record(meta?.last_run);
    const previous = lastRun && usageRow(lastRun, 0);
    if (previous) usage.push(previous);
  }
  return {
    usageHistory: mergeRows(usage, liveUsage, INFERENCE_USAGE_LIMIT)
      .map(({ model, usage }) => ({ model, usage })),
    inferenceNotices: mergeRows(notices, liveNotices, INFERENCE_NOTICE_LIMIT)
      .map(({ message }) => message),
  };
}
