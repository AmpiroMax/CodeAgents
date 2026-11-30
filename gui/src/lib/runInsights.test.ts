import { describe, expect, it } from "vitest";
import type { WireMessage } from "./api";
import {
  CONTINUE_PROMPT,
  STOP_ACTION_LABELS,
  contextFill,
  formatRate,
  formatTokens,
  isSlowNotice,
  lastRunOutcome,
  lastUserMessage,
  latestSlowNotice,
  outcomeFromMeta,
  parseSlowNotice,
  slowNoticeText,
  stopInfo,
  turnStats,
  type RunOutcome,
} from "./runInsights";
import { applyRunEvent, initialRunState, settleRun, type ChatRunState } from "./runState";
import type { RunEvent } from "./sessionsApi";

const SLOW =
  "Generation slowed to 7.1 tok/s (usually ~21 tok/s for qwen3:32b). The Mac may be thermally " +
  "throttling, swapping, or running another model at the same time.";

function outcome(over: Partial<RunOutcome> = {}): RunOutcome {
  return { runId: "r1", status: "completed", stopReason: "completed", model: "m", usage: null, ...over };
}

function feed(events: RunEvent[], state: ChatRunState = initialRunState("c1")): ChatRunState {
  return events.reduce((s, ev) => applyRunEvent(s, ev, 1000), state);
}

const runEvents = (stopReason: string, status = "completed"): RunEvent[] => [
  { type: "run_start", seq: 1, run_id: "r1", user_text: "hi", mode: "agent", model: "auto" },
  { type: "model_info", seq: 2, run_id: "r1", model: "qwen3:32b" },
  { type: "delta", seq: 3, run_id: "r1", content: "Hel" },
  {
    type: "context_usage",
    seq: 4,
    run_id: "r1",
    prompt_tokens: 9000,
    completion_tokens: 200,
    total_tokens: 9200,
    context_window: 32768,
    tokens_per_second: 18.25,
    prompt_tokens_per_second: 400,
  },
  { type: "notice", seq: 5, run_id: "r1", level: "warn", message: SLOW },
  { type: "done", seq: 6, run_id: "r1", model: "qwen3:32b", stop_reason: stopReason },
  { type: "run_end", seq: 7, run_id: "r1", status },
];

describe("stopInfo", () => {
  it("keeps the actual runtime error visible after reloading a failed chat", () => {
    const meta = { last_run: { status: "error", stop_reason: "error", error_message: "Connection refused" } };
    expect(stopInfo(lastRunOutcome(null, meta))?.detail).toBe("Connection refused");
  });

  it("says nothing for a normal finish", () => {
    expect(stopInfo(null)).toBeNull();
    expect(stopInfo(outcome())).toBeNull();
    expect(stopInfo(outcome({ stopReason: null }))).toBeNull();
  });

  it("explains each stop reason in Russian with the right buttons", () => {
    const stalled = stopInfo(outcome({ status: "error", stopReason: "stalled" }))!;
    expect(stalled).toMatchObject({ tone: "error", title: "Модель замолчала и запуск остановлен" });
    expect(stalled.actions).toEqual(["retry", "switch_model"]);

    const stuck = stopInfo(outcome({ stopReason: "stuck" }))!;
    expect(stuck.title).toBe("Агент зациклился — остановлен");
    expect(stuck.actions).toContain("retry");

    const limit = stopInfo(outcome({ stopReason: "max_turns" }))!;
    expect(limit.title).toBe("Достигнут лимит шагов");
    expect(limit.actions).toEqual(["continue", "retry", "switch_model"]);

    expect(stopInfo(outcome({ stopReason: "empty_turns" }))!.title).toMatch(/пустотой/);
    expect(stopInfo(outcome({ status: "error", stopReason: "error" }))!.tone).toBe("error");
  });

  it("covers errors without a done event, cancels and future reasons", () => {
    expect(stopInfo(outcome({ status: "error", stopReason: null }))).toMatchObject({
      tone: "error",
      title: "Запуск завершился ошибкой",
    });
    const cancelled = stopInfo(outcome({ status: "cancelled", stopReason: null }))!;
    expect(cancelled).toMatchObject({ tone: "info", title: "Запуск остановлен" });
    expect(cancelled.actions).toEqual(["continue", "retry"]);

    const time = stopInfo(outcome({ stopReason: "time_limit" }))!;
    expect(time.title).toBe("Превышен лимит времени — запуск остановлен");
    expect(time.detail).toContain("time_limit");
    expect(stopInfo(outcome({ stopReason: "context_overflow" }))!.title).toBe(
      "Достигнут лимит — запуск остановлен",
    );
    const odd = stopInfo(outcome({ stopReason: "unplugged" }))!;
    expect(odd).toMatchObject({ title: "Запуск остановлен", detail: "Причина: unplugged." });
  });

  it("labels the actions", () => {
    expect(STOP_ACTION_LABELS).toEqual({
      retry: "Повторить",
      continue: "Продолжить",
      switch_model: "Сменить модель",
    });
    expect(CONTINUE_PROMPT).toMatch(/^Продолжай/);
  });
});

describe("lastRunOutcome", () => {
  const meta = (over: Record<string, unknown> = {}) => ({
    last_run: {
      run_id: "r0",
      status: "error",
      stop_reason: "stuck",
      model: "gemma",
      ended_at: "2026-10-14T10:00:00Z",
      usage: { prompt_tokens: 100, completion_tokens: 5, total_tokens: 105, context_window: 8192, tokens_per_second: 30 },
      ...over,
    },
  });

  it("is null while a run is active", () => {
    const live = feed(runEvents("stalled").slice(0, 3));
    expect(lastRunOutcome(live, meta())).toBeNull();
  });

  it("reads the run this window saw end", () => {
    const ended = feed(runEvents("stalled", "error"));
    expect(lastRunOutcome(ended, meta())).toEqual({
      runId: "r1",
      status: "error",
      stopReason: "stalled",
      model: "qwen3:32b",
      usage: {
        prompt_tokens: 9000,
        completion_tokens: 200,
        total_tokens: 9200,
        context_window: 32768,
        tokens_per_second: 18.25,
        prompt_tokens_per_second: 400,
      },
    });
    // After the reload the persisted record of the same run agrees.
    expect(lastRunOutcome(settleRun(ended), meta({ run_id: "r1" }))?.stopReason).toBe("stalled");
  });

  it("falls back to meta.last_run after a reload or a newer run elsewhere", () => {
    expect(lastRunOutcome(initialRunState("c1"), meta())).toMatchObject({
      runId: "r0",
      status: "error",
      stopReason: "stuck",
      model: "gemma",
    });
    expect(lastRunOutcome(null, meta())?.usage?.tokens_per_second).toBe(30);
    const ended = settleRun(feed(runEvents("completed")));
    expect(lastRunOutcome(ended, meta({ run_id: "r9" }))?.runId).toBe("r9");
    expect(lastRunOutcome(null, {})).toBeNull();
    expect(outcomeFromMeta({ last_run: { status: "exploded" } })).toBeNull();
    expect(outcomeFromMeta({ last_run: "nope" })).toBeNull();
  });
});

describe("turnStats", () => {
  it("shows the live turn's model, speed and context", () => {
    const live = feed(runEvents("completed").slice(0, 4));
    expect(turnStats(live, null)).toEqual({
      model: "qwen3:32b",
      tokensPerSecond: 18.25,
      promptTokensPerSecond: 400,
      used: 9200,
      total: 32768,
      live: true,
    });
  });

  it("falls back to the last finished run", () => {
    const stats = turnStats(
      null,
      outcome({
        model: "gemma",
        usage: { prompt_tokens: 100, completion_tokens: 20, total_tokens: 0, context_window: 8192 },
      }),
    );
    expect(stats).toMatchObject({ model: "gemma", used: 120, total: 8192, live: false, tokensPerSecond: null });
    expect(turnStats(null, null)).toBeNull();
  });
});

describe("formatting", () => {
  it("formats rates, token counts and the fill", () => {
    expect(formatRate(18.25)).toBe("18.3");
    expect(formatRate(142.4)).toBe("142");
    expect(formatRate(null)).toBe("");
    expect(formatRate(0)).toBe("");
    expect(formatTokens(9200)).toBe("9.2k");
    expect(formatTokens(32768)).toBe("33k");
    expect(formatTokens(512)).toBe("512");
    expect(contextFill(8192, 32768)).toBe(0.25);
    expect(contextFill(50000, 32768)).toBe(1);
    expect(contextFill(10, 0)).toBe(0);
  });
});

describe("slow notices", () => {
  it("recognises and rewords the speed-drop notice", () => {
    expect(parseSlowNotice(SLOW)).toEqual({ tps: 7.1, usual: 21, model: "qwen3:32b" });
    expect(isSlowNotice(SLOW)).toBe(true);
    expect(isSlowNotice("The GPU is throttling")).toBe(true);
    expect(isSlowNotice("Auto-continue (1/3): empty turn")).toBe(false);
    expect(slowNoticeText(SLOW)).toMatch(/^Модель замедлилась: 7\.1 ток\/с вместо обычных ~21\./);
    expect(slowNoticeText("other")).toBe("other");
  });

  it("finds the run's latest one", () => {
    expect(feed(runEvents("completed")).inferenceNotices).toContain(SLOW);
    expect(latestSlowNotice(feed(runEvents("completed").slice(0, 4)).items)).toBeNull();
  });
});

describe("lastUserMessage", () => {
  it("picks the newest user message and its text", () => {
    const messages: WireMessage[] = [
      { role: "user", index: 0, content: [{ type: "text", text: "first" }] },
      { role: "assistant", index: 1, content: [{ type: "text", text: "ok" }] },
      {
        role: "user",
        index: 2,
        content: [{ type: "audio", audio: "транскрипт", path: "a.wav", attachment_id: "a_1" }],
      },
      { role: "assistant", index: 3, content: [{ type: "text", text: "partial" }] },
    ];
    expect(lastUserMessage(messages)).toEqual({ index: 2, text: "" });
    expect(lastUserMessage(messages.slice(0, 2))).toEqual({ index: 0, text: "first" });
    expect(lastUserMessage([])).toBeNull();
  });
});
