/**
 * What the chat shows about the current or last run, besides the timeline:
 * why it stopped (``done.stop_reason`` / ``run_end.status``, or
 * ``meta.last_run`` after a reload — docs/api-sessions-v2.md), the model's
 * speed and context fill (``context_usage``), and the "generation slowed"
 * notice (``core/orchestrator.py`` → ``_speed_drop_notice``).
 *
 * Pure: everything here runs under vitest.
 */
import type { WireMessage } from "./api";
import type { ChatRunState, RunEndStatus } from "./runState";
import { blockPreview, contextUsageFromRow, type ContextUsageRow, type TimelineItem } from "./timeline";

export type RunOutcome = {
  runId: string | null;
  status: RunEndStatus;
  /** ``done.stop_reason``; ``null`` when the run never sent ``done``
   *  (cancelled, crashed, older server). */
  stopReason: string | null;
  errorMessage?: string;
  model: string | null;
  usage: ContextUsageRow | null;
};

function str(value: unknown): string {
  return typeof value === "string" ? value : "";
}

/** ``meta.last_run.usage`` → ``ContextUsageRow``. */
export function usageFromMeta(raw: unknown): ContextUsageRow | null {
  if (!raw || typeof raw !== "object") return null;
  return contextUsageFromRow({ ...raw, type: "context_usage" });
}

/** ``chat.meta.last_run`` → ``RunOutcome`` (``null`` if absent/malformed). */
export function outcomeFromMeta(meta: Record<string, unknown> | null | undefined): RunOutcome | null {
  const raw = meta?.last_run;
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  const status = str(r.status);
  if (status !== "completed" && status !== "cancelled" && status !== "error") return null;
  return {
    runId: str(r.run_id) || null,
    status,
    stopReason: str(r.stop_reason) || null,
    ...(str(r.error_message) && { errorMessage: str(r.error_message) }),
    model: str(r.model) || null,
    usage: usageFromMeta(r.usage),
  };
}

function lastOf<K extends TimelineItem["kind"]>(
  items: TimelineItem[],
  kind: K,
): Extract<TimelineItem, { kind: K }> | null {
  for (let i = items.length - 1; i >= 0; i -= 1) {
    const item = items[i]!;
    if (item.kind === kind) return item as Extract<TimelineItem, { kind: K }>;
  }
  return null;
}

/** The model the run's latest ``model_info`` named (else the requested one). */
export function runModel(run: ChatRunState): string | null {
  const announced = lastOf(run.items, "model");
  return announced?.model || run.model || null;
}

function outcomeFromRun(run: ChatRunState): RunOutcome {
  const done = lastOf(run.items, "done");
  const error = lastOf(run.items, "error");
  return {
    ...(error?.message && !error.id.startsWith("run-end-") && { errorMessage: error.message }),
    runId: run.runId,
    status: run.endStatus ?? "completed",
    stopReason: done?.stopReason || null,
    model: done?.model || runModel(run),
    usage: run.usage,
  };
}

/**
 * The open chat's latest finished run: the live run state when this
 * window saw it end (until the reload after it, the persisted meta is one
 * run behind), else ``meta.last_run``. ``null`` while a run is active.
 */
export function lastRunOutcome(
  run: ChatRunState | null | undefined,
  meta: Record<string, unknown> | null | undefined,
): RunOutcome | null {
  if (run && run.phase === "running" && !run.settled) return null;
  const persisted = outcomeFromMeta(meta);
  if (run && run.runId && run.phase === "ended") {
    if (!run.settled || !persisted || !persisted.runId || persisted.runId === run.runId) {
      return outcomeFromRun(run);
    }
  }
  return persisted;
}

// ── stop reasons ─────────────────────────────────────────────────────

export type StopAction = "retry" | "continue" | "switch_model";

export type StopInfo = {
  tone: "error" | "warn" | "info";
  title: string;
  detail: string;
  /** Buttons, in display order. */
  actions: StopAction[];
};

export const STOP_ACTION_LABELS: Record<StopAction, string> = {
  retry: "Повторить",
  continue: "Продолжить",
  switch_model: "Сменить модель",
};

/** What «Продолжить» sends as a new message. */
export const CONTINUE_PROMPT = "Продолжай с того места, где остановился.";

/**
 * Banner text for a run that did not simply complete; ``null`` for a
 * normal finish. Unknown reasons (newer servers) still get a banner.
 */
export function stopInfo(outcome: RunOutcome | null): StopInfo | null {
  if (!outcome) return null;
  const reason = (outcome.stopReason ?? "").trim().toLowerCase();
  if (outcome.status === "cancelled") {
    return {
      tone: "info",
      title: "Запуск остановлен",
      detail: "Вы остановили запуск. Можно продолжить с того же места или повторить запрос.",
      actions: ["continue", "retry"],
    };
  }
  if (!reason || reason === "completed") {
    if (outcome.status !== "error") return null;
    return {
      tone: "error",
      title: "Запуск завершился ошибкой",
      detail: outcome.errorMessage || "Повторите запрос или выберите другую модель.",
      actions: ["retry", "switch_model"],
    };
  }
  switch (reason) {
    case "stalled":
      return {
        tone: "error",
        title: "Модель замолчала и запуск остановлен",
        detail:
          "Модель дважды подряд перестала отвечать. Сервер моделей мог быть перегружен, уйти в своп " +
          "или перегреться. Повторите или выберите модель полегче.",
        actions: ["retry", "switch_model"],
      };
    case "stuck":
      return {
        tone: "warn",
        title: "Агент зациклился — остановлен",
        detail: "Он раз за разом повторял одни и те же действия. Повторите с уточнением или смените модель.",
        actions: ["retry", "switch_model"],
      };
    case "max_turns":
      return {
        tone: "warn",
        title: "Достигнут лимит шагов",
        detail: "Агент исчерпал лимит вызовов инструментов и подвёл итог. Можно продолжить с того же места.",
        actions: ["continue", "retry", "switch_model"],
      };
    case "empty_response":
      return { tone: "warn", title: "Модель завершила ход без ответа",
        detail: "Текст и вызовы инструментов отсутствуют.", actions: ["retry", "switch_model"] };
    case "empty_turns":
      return {
        tone: "warn",
        title: "Модель отвечала пустотой — запуск остановлен",
        detail: "Несколько ответов подряд были пустыми. Повторите или выберите другую модель.",
        actions: ["retry", "switch_model"],
      };
    case "output_limit":
      return {
        tone: "warn",
        title: "Модель исчерпала лимит генерации",
        detail: "Рассуждения тоже занимают выходные токены. Можно продолжить с меньшего шага.",
        actions: ["continue", "switch_model"],
      };
    case "error":
      return {
        tone: "error",
        title: "Запуск завершился ошибкой",
        detail: outcome.errorMessage || "Повторите запрос или выберите другую модель.",
        actions: ["retry", "switch_model"],
      };
  }
  if (/time|deadline|clock/.test(reason)) {
    return {
      tone: "warn",
      title: "Превышен лимит времени — запуск остановлен",
      detail: `Причина: ${outcome.stopReason}. Можно продолжить с того же места.`,
      actions: ["continue", "retry", "switch_model"],
    };
  }
  if (/limit|budget|context|token|overflow|max_/.test(reason)) {
    return {
      tone: "warn",
      title: "Достигнут лимит — запуск остановлен",
      detail: `Причина: ${outcome.stopReason}. Можно продолжить с того же места.`,
      actions: ["continue", "retry", "switch_model"],
    };
  }
  return {
    tone: "warn",
    title: "Запуск остановлен",
    detail: `Причина: ${outcome.stopReason}.`,
    actions: ["retry", "switch_model"],
  };
}

// ── speed and context fill ───────────────────────────────────────────

export type TurnStats = {
  /** The model that answered (``model_info``), if known. */
  model: string | null;
  firstTokenSeconds?: number;
  tokensPerSecond: number | null;
  promptTokensPerSecond: number | null;
  /** Tokens in the context after the turn (prompt + reply). */
  used: number;
  /** Context window; 0 when unknown. */
  total: number;
  /** From the run in progress (vs. the last finished one). */
  live: boolean;
};

/** Stats of the run in progress, else of the last finished run. */
export function turnStats(
  run: ChatRunState | null | undefined,
  outcome: RunOutcome | null,
): TurnStats | null {
  const live = !!run && run.phase === "running" && !run.settled;
  const usage = live ? run!.usage : (outcome?.usage ?? null);
  const model = live ? runModel(run!) : (outcome?.model ?? null);
  if (!usage && !model) return null;
  const used = usage
    ? usage.total_tokens || usage.prompt_tokens + usage.completion_tokens
    : 0;
  return {
    model,
    firstTokenSeconds: usage?.first_token_seconds,
    tokensPerSecond: usage?.tokens_per_second ?? null,
    promptTokensPerSecond: usage?.prompt_tokens_per_second ?? null,
    used,
    total: usage?.context_window ?? 0,
    live,
  };
}

/** ``0.42`` → the bar is 42 % full; clamped to 0…1, 0 when unknown. */
export function contextFill(used: number, total: number): number {
  if (!(total > 0) || !(used > 0)) return 0;
  return Math.min(1, used / total);
}

/** ``12345`` → ``"12k"``, ``1500`` → ``"1.5k"``, ``900`` → ``"900"``. */
export function formatTokens(value: number): string {
  if (value >= 1000) {
    const k = value / 1000;
    return `${k >= 10 ? Math.round(k) : k.toFixed(1)}k`;
  }
  return String(Math.max(0, Math.round(value)));
}

/** ``23.456`` → ``"23.5"``, ``142.3`` → ``"142"``. */
export function formatRate(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) return "";
  return value >= 100 ? String(Math.round(value)) : value.toFixed(1);
}

// ── "generation slowed" notice ───────────────────────────────────────

const SLOW_RE = /slowed to ([\d.]+) tok\/s \(usually ~([\d.]+) tok\/s for (.+?)\)/i;

export function parseSlowNotice(
  message: string,
): { tps: number; usual: number; model: string } | null {
  const m = SLOW_RE.exec(message);
  if (!m) return null;
  const tps = Number(m[1]);
  const usual = Number(m[2]);
  if (!Number.isFinite(tps) || !Number.isFinite(usual)) return null;
  return { tps, usual, model: m[3]! };
}

/** The speed-drop warning (``Generation slowed to … tok/s``) or another
 *  throttling notice. */
export function isSlowNotice(message: string): boolean {
  return SLOW_RE.test(message) || /\bthrottl|slowed down|generation slowed/i.test(message);
}

/** Short Russian wording for the status line / timeline. */
export function slowNoticeText(message: string): string {
  const parsed = parseSlowNotice(message);
  if (!parsed) return message;
  return (
    `Модель замедлилась: ${formatRate(parsed.tps)} ток/с вместо обычных ~${Math.round(parsed.usual)}. ` +
    "Возможно, Mac перегрелся, ушёл в своп или параллельно работает другая модель."
  );
}

/** The run's latest slow-down notice, if any. */
export function latestSlowNotice(items: TimelineItem[]): string | null {
  for (let i = items.length - 1; i >= 0; i -= 1) {
    const item = items[i]!;
    if (item.kind === "notice" && isSlowNotice(item.message)) return item.message;
  }
  return null;
}

// ── the message «Повторить» re-runs ──────────────────────────────────

/** The last stored user message (``index`` + its text), if any. */
export function lastUserMessage(messages: WireMessage[]): { index: number; text: string } | null {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const m = messages[i]!;
    if (m.role !== "user") continue;
    const text = m.content
      .map((block) => blockPreview(block).text)
      .filter(Boolean)
      .join("\n\n")
      .trim();
    return { index: m.index, text };
  }
  return null;
}
