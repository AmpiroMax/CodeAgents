import { createElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { stopInfo, type RunOutcome } from "../lib/runInsights";
import type { AudioRef, TimelineItem } from "../lib/timeline";
import { ChatTimeline, hasItemsAfter } from "./ChatTimeline";
import { StatusBar } from "./StatusBar";
import { StopBanner, StopBannerView } from "./StopBanner";
import { TranscriptBlock, TranscriptEditContext, TranscriptEditorView } from "./TranscriptEditor";

const SLOW =
  "Generation slowed to 7.1 tok/s (usually ~21 tok/s for qwen3:32b). The Mac may be thermally throttling.";

const render = (node: ReactNode) => renderToStaticMarkup(node as never);

function outcome(over: Partial<RunOutcome> = {}): RunOutcome {
  return { runId: "r1", status: "error", stopReason: "stalled", model: "qwen3:32b", usage: null, ...over };
}

describe("StopBanner", () => {
  const banner = (o: RunOutcome | null) =>
    render(
      createElement(StopBanner, {
        outcome: o,
        onRetry: vi.fn(),
        onContinue: vi.fn(),
        onSwitchModel: vi.fn(),
      }),
    );

  it("renders nothing for a completed run or while running", () => {
    expect(banner(null)).toBe("");
    expect(banner(outcome({ status: "completed", stopReason: "completed" }))).toBe("");
  });

  it("explains a stalled run with «Повторить» and «Сменить модель»", () => {
    const html = banner(outcome());
    expect(html).toContain("stop-banner-error");
    expect(html).toContain('role="alert"');
    expect(html).toContain("Модель замолчала и запуск остановлен");
    expect(html).toContain(">Повторить<");
    expect(html).toContain(">Сменить модель<");
    expect(html).not.toContain("Продолжить");
  });

  it("offers «Продолжить» first at the step limit", () => {
    const html = banner(outcome({ status: "completed", stopReason: "max_turns" }));
    expect(html).toContain("Достигнут лимит шагов");
    expect(html.indexOf("Продолжить")).toBeLessThan(html.indexOf("Повторить"));
    expect(html).toMatch(/class="primary"[^>]*>Продолжить</);
  });

  it("shows progress and errors in the view", () => {
    const html = render(
      createElement(StopBannerView, {
        info: stopInfo(outcome({ status: "completed", stopReason: "stuck" }))!,
        busy: "retry",
        error: "Чат ещё работает",
        onAction: vi.fn(),
        onDismiss: vi.fn(),
      }),
    );
    expect(html).toContain("Агент зациклился — остановлен");
    expect(html).toContain("Чат ещё работает");
    expect(html).toContain(">…<"); // the retry button is in flight
    expect((html.match(/disabled=""/g) ?? []).length).toBe(2); // retry + switch model
  });
});

describe("StatusBar turn stats", () => {
  const bar = (props: Record<string, unknown>) =>
    render(
      createElement(StatusBar, {
        streaming: false,
        usage: null,
        healthOk: true,
        serverVersion: "3.1.1",
        model: "auto",
        ...props,
      }),
    );

  it("shows the answering model, tok/s and a context bar", () => {
    const html = bar({
      turn: {
        model: "qwen3:32b",
        tokensPerSecond: 18.25,
        promptTokensPerSecond: 400,
        used: 8192,
        total: 32768,
        live: false,
      },
    });
    expect(html).toContain('<span class="turn-model">qwen3:32b</span>');
    expect(html).toContain("18.3 ток/с");
    expect(html).toContain('class="ctx-meter-fill" style="width:25%"');
    expect(html).toContain("8.2k / 33k");
    expect(html).toContain("Чтение промпта: 400 ток/с");
    expect(html).not.toContain("медленно");
  });

  it("marks a slow turn quietly and warns when the context is nearly full", () => {
    const html = bar({
      model: "qwen3:32b",
      turn: { model: "qwen3:32b", tokensPerSecond: 7.1, promptTokensPerSecond: null, used: 30000, total: 32768, live: true },
      slowNotice: SLOW,
    });
    expect(html).not.toContain("turn-model"); // same as the selected model
    expect(html).toContain('class="turn-rate slow"');
    expect(html).toContain('<span class="slow-tag">медленно</span>');
    expect(html).toContain("Модель замедлилась: 7.1 ток/с");
    expect(html).toContain("status-context warn");
  });

  it("falls back to the budget preview before any turn", () => {
    const html = bar({
      budget: {
        model: "m",
        last_prompt_tokens: 0,
        estimated_next: 2048,
        context_window: 8192,
        warn: false,
        calibration: {},
      },
    });
    expect(html).toContain("2.0k / 8.2k");
    expect(html).not.toContain("turn-stats");
  });
});

const clip: AudioRef = {
  attachmentId: "a_1",
  name: "voice.webm",
  durationS: 2,
  mime: "audio/webm",
  transcript: "найди погоду в масве",
};

describe("transcript editing", () => {
  const withEdit = (node: ReactNode, dropsLater = false) =>
    render(
      createElement(
        TranscriptEditContext.Provider,
        { value: { dropsLater: () => dropsLater, submit: vi.fn() } },
        node,
      ),
    );

  it("offers «Исправить расшифровку» on a stored voice message of an idle chat", () => {
    const html = withEdit(createElement(TranscriptBlock, { clip, messageIndex: 0 }));
    expect(html).toContain("найди погоду в масве");
    expect(html).toContain(">Исправить расшифровку<");
  });

  it("hides the button while running, for unsent messages and file-only clips", () => {
    expect(render(createElement(TranscriptBlock, { clip, messageIndex: 0 }))).not.toContain("Исправить");
    expect(withEdit(createElement(TranscriptBlock, { clip }))).not.toContain("Исправить");
    expect(withEdit(createElement(TranscriptBlock, { clip: { ...clip, attachmentId: null }, messageIndex: 0 }))).not.toContain(
      "Исправить",
    );
  });

  it("marks a corrected transcript and lets a missing one be typed in", () => {
    const edited = withEdit(createElement(TranscriptBlock, { clip: { ...clip, transcriptEdited: true }, messageIndex: 0 }));
    expect(edited).toContain('<span class="transcript-edited-tag">исправлено</span>');
    const missing = withEdit(createElement(TranscriptBlock, { clip: { ...clip, transcript: undefined }, messageIndex: 0 }));
    expect(missing).toContain(">Ввести расшифровку<");
  });

  it("renders the editor with resend, save and the drop warning", () => {
    const props = {
      draft: "найди погоду в Москве",
      busy: false,
      error: null,
      dropsLater: true,
      onDraftChange: vi.fn(),
      onResend: vi.fn(),
      onSave: vi.fn(),
      onCancel: vi.fn(),
    };
    const html = render(createElement(TranscriptEditorView, props));
    expect(html).toContain(">найди погоду в Москве</textarea>");
    expect(html).toContain(">Отправить заново<");
    expect(html).toContain(">Сохранить<");
    expect(html).toContain("Ответы после этого сообщения будут удалены");
    const busy = render(createElement(TranscriptEditorView, { ...props, busy: true, dropsLater: false, error: "Ошибка" }));
    expect(busy).toContain("Отправка…");
    expect(busy).toContain('role="alert"');
    expect(busy).not.toContain("будут удалены");
    const empty = render(createElement(TranscriptEditorView, { ...props, draft: "  " }));
    expect((empty.match(/disabled=""/g) ?? []).length).toBe(2); // save + resend
  });
});

describe("ChatTimeline", () => {
  const items: TimelineItem[] = [
    { id: "u", kind: "message", role: "user", text: "", attachments: [], audio: [clip], messageIndex: 0 },
    { id: "a", kind: "message", role: "assistant", text: "В масве?", attachments: [], messageIndex: 1 },
    { id: "n", kind: "notice", level: "warn", message: SLOW },
  ];

  it("wires transcript editing, the slow notice and the footer", () => {
    const html = render(
      createElement(ChatTimeline, {
        items,
        onApproveTool: vi.fn(),
        onRejectTool: vi.fn(),
        transcriptEdit: { submit: vi.fn() },
        footer: createElement("div", { className: "footer-probe" }, "banner"),
      }),
    );
    expect(html).toContain(">Исправить расшифровку<");
    expect(html).toContain("notice-row notice-slow");
    expect(html).toContain("Модель замедлилась");
    expect(html).toContain('<div class="footer-probe">banner</div>');
  });

  it("knows what a rerun would drop", () => {
    expect(hasItemsAfter(items, 0)).toBe(true);
    expect(hasItemsAfter(items.slice(0, 1), 0)).toBe(false);
    expect(hasItemsAfter(items, 5)).toBe(false);
  });
});
