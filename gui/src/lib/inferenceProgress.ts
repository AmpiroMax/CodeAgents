import type { StreamRow } from "./ndjson";

export type FirstToolTiming = {
  first_tool_seconds?: number;
  first_tool_event_only?: true;
};

export function firstToolTiming(row: Record<string, unknown>): FirstToolTiming {
  const seconds = row.first_tool_seconds;
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) return {};
  return {
    first_tool_seconds: seconds,
    ...(row.first_tool_event_only === true && { first_tool_event_only: true as const }),
  };
}

const NONNEGATIVE_USAGE_FIELDS = [
  "prompt_processed_tokens", "cached_prompt_tokens", "prefill_seconds",
  "model_load_seconds", "first_text_seconds", "request_seconds",
  "context_fit_seconds", "model_prepare_seconds",
] as const;

export type ContextUsageRow = FirstToolTiming & Partial<Record<typeof NONNEGATIVE_USAGE_FIELDS[number], number>> & {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  context_window: number;
  estimated?: boolean;
  /** Decode speed of the model call (tok/s), when known. */
  tokens_per_second?: number;
  first_token_seconds?: number;
  /** Prompt prefill speed (tok/s), when the runtime reports it. */
  prompt_tokens_per_second?: number;
  prompt_breakdown?: Record<string, number>;
  prompt_change?: Record<string, number>;
  tool_schema_names?: string[];
};

export const TOOL_SCHEMA_NAME_LIMIT = 32;

export function toolSchemaNames(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const names = value.slice(0, TOOL_SCHEMA_NAME_LIMIT).filter((n): n is string =>
    typeof n === "string" && n.length > 0 && n.length <= 128);
  return names.length ? names : undefined;
}

export function tokenCounts(value: unknown): Record<string, number> | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const counts: Record<string, number> = {};
  for (const [key, raw] of Object.entries(value)) {
    if (typeof raw === "number" && Number.isSafeInteger(raw) && raw >= 0) counts[key] = raw;
  }
  return counts;
}

/** Extract a ``context_usage`` row into a typed object, or ``null`` if it isn't one. */
export function contextUsageFromRow(row: StreamRow): ContextUsageRow | null {
  return row.type === "context_usage" ? readContextUsage(row) : null;
}

/** Persisted usage has the same fields as the stream, without the event type. */
export function usageFromMeta(raw: unknown): ContextUsageRow | null {
  return raw && typeof raw === "object" ? readContextUsage({ ...raw }) : null;
}

export function readContextUsage(row: Record<string, unknown>): ContextUsageRow {
  const usage: ContextUsageRow = {
    ...firstToolTiming(row),
    prompt_tokens: Number(row.prompt_tokens ?? 0) || 0,
    completion_tokens: Number(row.completion_tokens ?? 0) || 0,
    total_tokens: Number(row.total_tokens ?? 0) || 0,
    context_window: Number(row.context_window ?? 0) || 0,
  };
  if (row.estimated === true) usage.estimated = true;
  const names = toolSchemaNames(row.tool_schema_names);
  if (names) usage.tool_schema_names = names;
  if (typeof row.first_token_seconds === "number" && row.first_token_seconds >= 0) {
    usage.first_token_seconds = row.first_token_seconds;
  }
  for (const field of ["tokens_per_second", "prompt_tokens_per_second"] as const) {
    const rate = Number(row[field]);
    if (Number.isFinite(rate) && rate > 0) usage[field] = rate;
  }
  for (const field of NONNEGATIVE_USAGE_FIELDS) {
    const value = row[field];
    if (typeof value === "number" && Number.isFinite(value) && value >= 0) usage[field] = value;
  }
  for (const field of ["prompt_breakdown", "prompt_change"] as const) {
    const counts = tokenCounts(row[field]);
    if (counts) usage[field] = counts;
  }
  return usage;
}

export type InferenceProgress = FirstToolTiming & {
  model: string;
  phase: "preparing" | "waiting" | "decoding";
  startedAt: number;
  window: number;
  input: number;
  output: number;
  rates: Record<string, number>;
  promptBreakdown?: Record<string, number>;
  promptChange?: Record<string, number>;
  toolSchemaNames?: string[];
};

export type UsageSample = { model: string | null; usage: ContextUsageRow };
export const TOKEN_WINDOWS = [100, 1000, 10000] as const;

export function inferenceProgress(
  row: StreamRow, now: number, previous: InferenceProgress | null,
): InferenceProgress | null {
  if (row.type !== "inference_progress" || typeof row.model !== "string") return null;
  if (row.phase !== "preparing" && row.phase !== "waiting" && row.phase !== "decoding") return null;
  return {
    ...firstToolTiming(row),
    model: row.model, phase: row.phase,
    startedAt: typeof row.request_started_epoch_ms === "number" ? row.request_started_epoch_ms
      : row.phase === "decoding" && previous?.model === row.model ? previous.startedAt : now,
    window: Number(row.context_window) || 0,
    input: Number(row.estimated_prompt_tokens) || 0,
    output: Number(row.estimated_output_tokens) || 0,
    rates: (row.rates ?? {}) as Record<string, number>,
    promptBreakdown: tokenCounts(row.prompt_breakdown),
    promptChange: tokenCounts(row.prompt_change),
    toolSchemaNames: toolSchemaNames(row.tool_schema_names) ?? (
      row.phase === "decoding" && previous?.model === row.model && previous.startedAt === row.request_started_epoch_ms
        ? previous.toolSchemaNames : undefined
    ),
  };
}

export function isInferenceNotice(row: StreamRow): boolean {
  return row.type === "notice" && (row.category === "inference"
    || /^(?:context(?:\s+\d|:| cap hit)|generation slowed|model (?:is |still )?(?:thinking|loading|writing))/i
      .test(String(row.message ?? "")));
}

/** Weight each contributing call by time. Partial calls use their measured average. */
export function rollingSpeed(
  history: readonly UsageSample[], model: string | null, tokens: number, phase: "input" | "output",
): number | null {
  let remaining = tokens;
  let seconds = 0;
  for (let i = history.length - 1; i >= 0 && remaining > 0; i--) {
    const sample = history[i]!;
    if (model && sample.model !== model) continue;
    const usage = sample.usage;
    const count = phase === "input" ? usage.prompt_processed_tokens ?? 0 : usage.completion_tokens;
    const rate = phase === "input" ? usage.prompt_tokens_per_second : usage.tokens_per_second;
    if (!rate || count <= 0) continue;
    const used = Math.min(count, remaining);
    remaining -= used;
    seconds += used / rate;
  }
  return remaining === 0 && seconds > 0 ? tokens / seconds : null;
}
