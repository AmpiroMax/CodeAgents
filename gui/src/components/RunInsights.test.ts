import { createElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { stopInfo, type RunOutcome } from "../lib/runInsights";
import type { AudioRef, TimelineItem } from "../lib/timeline";
import { ChatTimeline } from "./ChatTimeline";
import { StopBanner, StopBannerView } from "./StopBanner";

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

const clip: AudioRef = {
  attachmentId: "a_1",
  name: "voice.webm",
  durationS: 2,
  mime: "audio/webm",
  transcript: "найди погоду в масве",
};

describe("ChatTimeline", () => {
  const items: TimelineItem[] = [
    { id: "u", kind: "message", role: "user", text: "", attachments: [], audio: [clip], messageIndex: 0 },
    { id: "a", kind: "message", role: "assistant", text: "В масве?", attachments: [], messageIndex: 1 },
    { id: "n", kind: "notice", level: "warn", message: SLOW },
  ];

  it("renders historical playback, transcript text, the slow notice and the footer", () => {
    const html = render(
      createElement(ChatTimeline, {
        items,
        onApproveTool: vi.fn(),
        onRejectTool: vi.fn(),
        audioSrc: (id) => `/fixture/attachments/${id}`,
        footer: createElement("div", { className: "footer-probe" }, "banner"),
      }),
    );
    expect(html).toContain('<audio controls="" preload="metadata" src="/fixture/attachments/a_1">');
    expect(html).toContain('<div class="audio-clip-transcript">найди погоду в масве</div>');
    expect(html).not.toMatch(/<textarea|Исправить расшифровку|Отправить заново/);
    expect(html).toContain("notice-row notice-slow");
    expect(html).toContain("Модель замедлилась");
    expect(html).toContain('<div class="footer-probe">banner</div>');
  });

});
