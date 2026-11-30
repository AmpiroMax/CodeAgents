import type { StreamRow } from "./ndjson";
import { firstToolTiming, tokenCounts, toolSchemaNames, type ContextUsageRow, type FirstToolTiming } from "./timeline";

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
