import { describe, expect, it } from "vitest";
import type { WireMessage } from "./api";
import { applyRunEvent, initialRunState, type ChatRunState } from "./runState";
import type { RunEvent } from "./sessionsApi";
import {
  RETRACT_EVENT_TYPES,
  contextUsageFromRow,
  dropPartialTurn,
  retractFromRow,
  wireMessagesToTimeline,
  type TimelineItem,
} from "./timeline";

function feed(events: RunEvent[], state: ChatRunState = initialRunState("c1")): ChatRunState {
  return events.reduce((s, ev) => applyRunEvent(s, ev, 1000), state);
}

const ev = (seq: number, row: Record<string, unknown>): RunEvent =>
  ({ seq, run_id: "r1", ...row }) as RunEvent;

const firstTurn: RunEvent[] = [
  ev(1, { type: "run_start", user_text: "fix it", mode: "agent", model: "m" }),
  ev(2, { type: "model_info", model: "qwen3:32b" }),
  ev(3, { type: "delta", content: "Let me look." }),
  ev(4, { type: "tool_call_start", index: 0, name: "read_file" }),
  ev(5, { type: "tool_call", name: "read_file", arguments: '{"path":"a.py"}' }),
  ev(6, { type: "tool_result", name: "read_file", result: "print(1)" }),
];

describe("retract (a stalled request is re-sent)", () => {
  it("trims exactly what the cancelled request streamed", () => {
    const s = feed([
      ...firstTurn,
      // The next request: thinking and text, split into several bubbles.
      ev(7, { type: "thinking", content: "hmm, " }),
      ev(8, { type: "delta", content: "The bug " }),
      ev(9, { type: "thinking", content: "line 3?" }),
      ev(10, { type: "delta", content: "is in" }),
      ev(11, { type: "tool_call_start", index: 0, name: "edit_file" }),
      ev(12, { type: "tool_call_delta", index: 0, name: "edit_file", delta: '{"pa' }),
      ev(13, {
        type: "retract",
        reason: "stalled",
        text: "The bug is in",
        thinking: "hmm, line 3?",
        tool_calls: 1,
      }),
      ev(14, { type: "notice", level: "warn", message: "Model stalled. Retrying once." }),
    ]);
    expect(s.items.map((i) => i.kind)).toEqual(["model", "assistant-live", "tool", "notice"]);
    expect(s.items[1]).toMatchObject({ kind: "assistant-live", content: "Let me look." });
    expect(s.items[2]).toMatchObject({ kind: "tool", name: "read_file", status: "done" });
    expect(s.lastSeq).toBe(14);

    // The retried request streams into a fresh bubble.
    const after = feed([ev(15, { type: "delta", content: "Fixed." })], s);
    expect(after.items.at(-1)).toMatchObject({ kind: "assistant-live", content: "Fixed." });
  });

  it("trims only the suffix of a bubble that began before the request", () => {
    const s = feed([
      ev(1, { type: "run_start", user_text: "q", mode: "ask", model: "m" }),
      ev(2, { type: "delta", content: "Answer: " }),
      ev(3, { type: "delta", content: "forty" }),
      ev(4, { type: "retract", reason: "stalled", text: "forty", thinking: "", tool_calls: 0 }),
    ]);
    expect(s.items).toEqual([{ id: "assistant-live-0", kind: "assistant-live", content: "Answer: " }]);
  });

  it("never removes a finished tool call or result", () => {
    const s = feed([
      ...firstTurn,
      ev(7, { type: "tool_call_start", index: 0, name: "bash" }),
      ev(8, { type: "tool_call", name: "bash", arguments: '{"command":"ls"}' }),
      ev(9, { type: "retract", reason: "stalled", text: "", thinking: "", tool_calls: 2 }),
    ]);
    const tools = s.items.filter((i) => i.kind === "tool");
    expect(tools.map((t) => (t.kind === "tool" ? t.name : ""))).toEqual(["read_file", "bash"]);
  });

  it.each([...RETRACT_EVENT_TYPES])("%s without details drops the whole partial turn", (type) => {
    const s = feed([
      ...firstTurn,
      ev(7, { type: "thinking", content: "hmm" }),
      ev(8, { type: "delta", content: "The bug is in" }),
      ev(9, { type: "tool_call_start", index: 0, name: "edit_file" }),
      ev(10, { type: "notice", level: "warn", message: "Model stalled. Retrying once." }),
      ev(11, { type }),
    ]);
    const kinds = s.items.map((i) => i.kind);
    // The previous turn (text + finished tool) stays; the stalled one goes.
    expect(kinds).toEqual(["model", "assistant-live", "tool", "notice"]);
    expect(s.items[1]).toMatchObject({ kind: "assistant-live", content: "Let me look." });
    expect(s.items[2]).toMatchObject({ kind: "tool", status: "done" });
    expect(s.lastSeq).toBe(11);

    // The retried turn streams into a fresh bubble.
    const after = feed([ev(12, { type: "delta", content: "Fixed." })], s);
    expect(after.items.at(-1)).toMatchObject({ kind: "assistant-live", content: "Fixed." });
  });

  it("keeps everything when the turn had produced nothing yet", () => {
    const s = feed(firstTurn);
    const next = applyRunEvent(s, ev(7, { type: "turn_restart", reason: "stalled" }));
    expect(next.items).toBe(s.items);
    expect(next.lastSeq).toBe(7);
    const empty = { type: "retract", text: "", thinking: "", tool_calls: 0 };
    expect(applyRunEvent(s, ev(7, empty)).items).toBe(s.items);
  });

  it("is ignored when replayed", () => {
    const row = { type: "retract", text: "x", thinking: "", tool_calls: 0 };
    const s = feed([...firstTurn, ev(7, { type: "delta", content: "yx" }), ev(8, row)]);
    expect(s.items.at(-1)).toMatchObject({ kind: "assistant-live", content: "y" });
    expect(applyRunEvent(s, ev(8, row))).toBe(s);
  });

  it("parses the event", () => {
    expect(retractFromRow({ type: "retract", text: "a", thinking: "b", tool_calls: 2 })).toEqual({
      text: "a",
      thinking: "b",
      toolCalls: 2,
    });
    expect(retractFromRow({ type: "turn_restart" })).toEqual({});
  });

  it("dropPartialTurn keeps pending and finished tools, notices and errors", () => {
    const items: TimelineItem[] = [
      { id: "1", kind: "message", role: "user", text: "q", attachments: [] },
      { id: "2", kind: "tool", name: "bash", status: "pending", args: "{}", output: "", deltas: "", startedAt: 1 },
      { id: "3", kind: "error", message: "runtime error" },
      { id: "4", kind: "assistant-live", content: "par" },
      { id: "5", kind: "tool", name: "x", status: "running", args: "{\"a\":1}", output: "", deltas: "", startedAt: 1 },
    ];
    // A running tool with its full call is real work, not a partial reply.
    expect(dropPartialTurn(items)).toBe(items);
    const trailing: TimelineItem[] = [...items.slice(0, 4)];
    expect(dropPartialTurn(trailing).map((i) => i.id)).toEqual(["1", "2", "3"]);
    expect(dropPartialTurn([])).toEqual([]);
  });
});

describe("context_usage speed fields", () => {
  it("keeps decode and prefill speed when present", () => {
    expect(
      contextUsageFromRow({
        type: "context_usage",
        prompt_tokens: 10,
        completion_tokens: 2,
        total_tokens: 12,
        context_window: 64,
        tokens_per_second: 21.5,
        prompt_tokens_per_second: 350,
      }),
    ).toEqual({
      prompt_tokens: 10,
      completion_tokens: 2,
      total_tokens: 12,
      context_window: 64,
      tokens_per_second: 21.5,
      prompt_tokens_per_second: 350,
    });
    const none = contextUsageFromRow({ type: "context_usage", tokens_per_second: null });
    expect(none).not.toHaveProperty("tokens_per_second");
  });
});

describe("persisted voice messages", () => {
  it("carry the message index and the corrected-transcript flag", () => {
    const messages: WireMessage[] = [
      {
        role: "user",
        index: 4,
        content: [
          {
            type: "audio",
            audio: "найди погоду в Москве",
            path: "a_1.wav",
            attachment_id: "a_1",
            name: "voice.webm",
            duration_s: 2,
            mime: "audio/webm",
            meta: { transcript_edited: true, transcript_original: "найди погоду в масве" },
          },
        ],
      },
    ];
    const [item] = wireMessagesToTimeline(messages);
    expect(item).toMatchObject({ kind: "message", role: "user", messageIndex: 4 });
    const clip = item!.kind === "message" ? item!.audio?.[0] : undefined;
    expect(clip).toMatchObject({
      attachmentId: "a_1",
      transcript: "найди погоду в Москве",
      transcriptEdited: true,
    });
  });
});
