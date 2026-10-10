import { describe, expect, it } from "vitest";
import type { WireMessage } from "./api";
import {
  applyRunEvent,
  initialRunState,
  isLiveVisible,
  isRunActive,
  mergePersistedWithRun,
  pendingToolOf,
  reconnectDelay,
  settleRun,
  type ChatRunState,
} from "./runState";
import type { RunEvent } from "./sessionsApi";

function feed(state: ChatRunState, events: RunEvent[]): ChatRunState {
  return events.reduce((s, ev) => applyRunEvent(s, ev, 1000), state);
}

const start = (seq: number, run = "r1", text = "hi"): RunEvent => ({
  type: "run_start",
  seq,
  run_id: run,
  user_text: text,
  mode: "agent",
  model: "m",
});

const user = (index: number, text: string): WireMessage => ({
  role: "user",
  index,
  content: [{ type: "text", text }],
});
const assistant = (index: number, text: string): WireMessage => ({
  role: "assistant",
  index,
  content: [{ type: "text", text }],
});

describe("applyRunEvent — seq bookkeeping", () => {
  it("advances lastSeq and ignores replayed duplicates", () => {
    let s = feed(initialRunState("c1"), [
      start(1),
      { type: "delta", seq: 2, run_id: "r1", content: "Hel" },
      { type: "delta", seq: 3, run_id: "r1", content: "lo" },
    ]);
    expect(s.lastSeq).toBe(3);
    // Reconnect replay re-sends 2 and 3, then a new 4.
    const before = s;
    s = applyRunEvent(s, { type: "delta", seq: 2, run_id: "r1", content: "Hel" });
    expect(s).toBe(before); // same object → ignored
    s = feed(s, [
      { type: "delta", seq: 3, run_id: "r1", content: "lo" },
      { type: "delta", seq: 4, run_id: "r1", content: "!" },
    ]);
    expect(s.lastSeq).toBe(4);
    const live = s.items.find((i) => i.kind === "assistant-live");
    expect(live && live.kind === "assistant-live" ? live.content : "").toBe("Hello!");
  });

  it("tracks the user text, mode and model of run_start", () => {
    const s = feed(initialRunState("c1"), [start(1, "r1", "build snake")]);
    expect(s.phase).toBe("running");
    expect(s.userText).toBe("build snake");
    expect(s.mode).toBe("agent");
    expect(isRunActive(s)).toBe(true);
    expect(isLiveVisible(s)).toBe(true);
  });

  it("starts a fresh timeline for a new run", () => {
    let s = feed(initialRunState("c1"), [
      start(1, "r1"),
      { type: "delta", seq: 2, run_id: "r1", content: "first" },
      { type: "run_end", seq: 3, run_id: "r1", status: "completed" },
    ]);
    s = settleRun(s);
    s = feed(s, [start(4, "r2", "again"), { type: "delta", seq: 5, run_id: "r2", content: "second" }]);
    expect(s.runId).toBe("r2");
    expect(s.items).toHaveLength(1);
    expect(s.items[0]).toMatchObject({ kind: "assistant-live", content: "second" });
    expect(s.settled).toBe(false);
  });

  it("treats an event with an unseen run_id as the start of that run", () => {
    const s = feed(initialRunState("c1"), [{ type: "delta", seq: 9, run_id: "rX", content: "mid" }]);
    expect(s.runId).toBe("rX");
    expect(s.phase).toBe("running");
    expect(s.lastSeq).toBe(9);
  });

  it("idle only moves the cursor", () => {
    const s = applyRunEvent(initialRunState("c1"), { type: "idle", seq: 12 });
    expect(s.lastSeq).toBe(12);
    expect(s.phase).toBe("idle");
    expect(isLiveVisible(s)).toBe(false);
  });

  it("keeps context_usage out of the timeline", () => {
    const s = feed(initialRunState("c1"), [
      start(1),
      {
        type: "context_usage",
        seq: 2,
        run_id: "r1",
        prompt_tokens: 10,
        completion_tokens: 2,
        total_tokens: 12,
        context_window: 100,
      },
    ]);
    expect(s.items).toHaveLength(0);
    expect(s.usage?.total_tokens).toBe(12);
  });
});

describe("applyRunEvent — server restart (seq starts again at 0)", () => {
  /** A tab that followed one run to seq 40 on the old server process. */
  function afterOldRun(): ChatRunState {
    const events: RunEvent[] = [{ type: "run_start", seq: 1, run_id: "r_old", user_text: "hi" }];
    for (let i = 2; i < 40; i += 1) events.push({ type: "delta", seq: i, run_id: "r_old", content: "x" });
    events.push({ type: "run_end", seq: 40, run_id: "r_old", status: "completed" });
    return settleRun(feed(initialRunState("c1"), events));
  }

  it("follows the new server's run although its seq is below the cursor (repro r4)", () => {
    let s = afterOldRun();
    expect(s.lastSeq).toBe(40);
    // The client reconnects with after=40; the restarted server sees a stale
    // cursor and replays the new run from seq 1.
    s = feed(s, [
      { seq: 1, run_id: "r_new", type: "run_start", user_text: "please run tests" },
      { seq: 2, run_id: "r_new", type: "model_info", model: "m" },
      { seq: 3, run_id: "r_new", type: "delta", content: "Running tests" },
      {
        seq: 4,
        run_id: "r_new",
        type: "tool_pending",
        decision_id: "d1",
        name: "bash",
        arguments: '{"command":"pytest"}',
      },
    ]);
    expect(s.runId).toBe("r_new");
    expect(s.lastSeq).toBe(4);
    expect(s.userText).toBe("please run tests");
    expect(isRunActive(s)).toBe(true); // Stop button
    expect(pendingToolOf(s)?.decision_id).toBe("d1"); // approval card
    const live = s.items.find((i) => i.kind === "assistant-live");
    expect(live && live.kind === "assistant-live" ? live.content : "").toBe("Running tests");
  });

  it("rewinds the cursor to an unseen run's event even without its run_start", () => {
    const s = applyRunEvent(afterOldRun(), { type: "delta", seq: 3, run_id: "r_new", content: "y" });
    expect(s.runId).toBe("r_new");
    expect(s.lastSeq).toBe(3);
    expect(isRunActive(s)).toBe(true);
  });

  it("idle carries the server's latest seq and rewinds a stale cursor", () => {
    let s = applyRunEvent(afterOldRun(), { type: "idle", seq: 0 });
    expect(s.lastSeq).toBe(0);
    expect(s.runId).toBe("r_old"); // nothing else changes
    // The next run on the new server starts at seq 1 and is applied normally.
    s = feed(s, [start(1, "r_new", "next"), { type: "delta", seq: 2, run_id: "r_new", content: "ok" }]);
    expect(s.runId).toBe("r_new");
    expect(s.lastSeq).toBe(2);
    expect(isRunActive(s)).toBe(true);
  });

  it("still drops replays of the current run and of runs it has seen before", () => {
    let s = feed(initialRunState("c1"), [
      start(1, "r1"),
      { type: "run_end", seq: 2, run_id: "r1", status: "completed" },
      start(3, "r2"),
      { type: "delta", seq: 4, run_id: "r2", content: "a" },
    ]);
    const before = s;
    s = applyRunEvent(s, { type: "delta", seq: 4, run_id: "r2", content: "a" });
    expect(s).toBe(before);
    s = applyRunEvent(s, { type: "run_end", seq: 2, run_id: "r1", status: "completed" });
    expect(s).toBe(before);
    s = applyRunEvent(s, { type: "idle", seq: 4 });
    expect(s).toBe(before);
  });
});

describe("applyRunEvent — run_end", () => {
  it("settles running/pending tools and freezes the run", () => {
    const s = feed(initialRunState("c1"), [
      start(1),
      { type: "tool_call_start", seq: 2, run_id: "r1", name: "shell", index: 0 },
      { type: "run_end", seq: 3, run_id: "r1", status: "completed" },
    ]);
    expect(s.phase).toBe("ended");
    expect(s.endStatus).toBe("completed");
    expect(s.items[0]).toMatchObject({ kind: "tool", status: "done" });
    expect(isRunActive(s)).toBe(false);
    // Live items stay visible until the persisted chat is reloaded.
    expect(isLiveVisible(s)).toBe(true);
    expect(isLiveVisible(settleRun(s))).toBe(false);
  });

  it("adds a notice for cancelled runs", () => {
    const s = feed(initialRunState("c1"), [
      start(1),
      { type: "run_end", seq: 2, run_id: "r1", status: "cancelled" },
    ]);
    expect(s.endStatus).toBe("cancelled");
    expect(s.items.at(-1)).toMatchObject({ kind: "notice", message: "Run cancelled" });
  });

  it("settleRun after idle ends a stale running state", () => {
    const s = settleRun(feed(initialRunState("c1"), [start(1)]));
    expect(s.phase).toBe("ended");
    expect(s.settled).toBe(true);
  });
});

describe("applyRunEvent — permission prompts", () => {
  const pendingRun = () =>
    feed(initialRunState("c1"), [
      start(1),
      { type: "tool_call_start", seq: 2, run_id: "r1", name: "write_file", index: 0 },
      { type: "tool_call", seq: 3, run_id: "r1", name: "write_file", arguments: '{"path":"a"}' },
      {
        type: "tool_pending",
        seq: 4,
        run_id: "r1",
        name: "write_file",
        arguments: '{"path":"a"}',
        decision_id: "d1",
        warning: "writes",
      },
    ]);

  it("turns the announced call into the pending card (no duplicate)", () => {
    const s = pendingRun();
    const tools = s.items.filter((i) => i.kind === "tool");
    expect(tools).toHaveLength(1);
    expect(tools[0]).toMatchObject({ status: "pending", decisionId: "d1", warning: "writes" });
    expect(pendingToolOf(s)?.decision_id).toBe("d1");
  });

  it("any further progress means the decision was made elsewhere", () => {
    const s = feed(pendingRun(), [
      { type: "tool_result", seq: 5, run_id: "r1", name: "write_file", result: '{"status":"ok"}' },
    ]);
    expect(pendingToolOf(s)).toBeNull();
    expect(s.items.find((i) => i.kind === "tool")).toMatchObject({ status: "done" });
  });

  it("a rejection result paints the card as an error", () => {
    const s = feed(pendingRun(), [
      {
        type: "tool_result",
        seq: 5,
        run_id: "r1",
        name: "write_file",
        result: '{"status":"rejected_by_user","tool":"write_file"}',
      },
    ]);
    expect(s.items.find((i) => i.kind === "tool")).toMatchObject({ status: "error" });
  });

  it("is not shown for a settled run", () => {
    expect(pendingToolOf(settleRun(pendingRun()))).toBeNull();
  });
});

describe("mergePersistedWithRun", () => {
  const live = (text: string) =>
    feed(initialRunState("c1"), [
      start(1, "r1", text),
      { type: "delta", seq: 2, run_id: "r1", content: "answer" },
    ]);

  it("returns the persisted chat untouched when nothing is live", () => {
    const messages = [user(0, "a"), assistant(1, "b")];
    const out = mergePersistedWithRun(messages, initialRunState("c1"));
    expect(out.messages).toBe(messages);
    expect(out.liveItems).toEqual([]);
    expect(out.echoUserText).toBeNull();
  });

  it("echoes the user text when the server copy isn't loaded yet", () => {
    const out = mergePersistedWithRun([user(0, "old"), assistant(1, "x")], live("new question"));
    expect(out.echoUserText).toBe("new question");
    expect(out.messages).toHaveLength(2);
    expect(out.liveItems).toHaveLength(1);
  });

  it("cuts persisted history after the run's user message (no duplicates)", () => {
    const persisted = [
      user(0, "old"),
      assistant(1, "x"),
      user(2, "new question"),
      assistant(3, "partial answer persisted mid-run"),
    ];
    const out = mergePersistedWithRun(persisted, live("new question"));
    expect(out.echoUserText).toBeNull();
    expect(out.messages.map((m) => m.index)).toEqual([0, 1, 2]);
  });
});

describe("voice messages", () => {
  const att = { attachment_id: "a_000000000001", kind: "audio", name: "voice.webm", mime: "audio/webm", bytes: 9, duration_s: 3.5 };
  const voiceRun = (text = "") =>
    feed(initialRunState("c1"), [
      { ...start(1, "r1", text), attachments: [att] },
      { type: "delta", seq: 2, run_id: "r1", content: "heard you" },
    ]);
  const voiceMessage = (index: number, text = ""): WireMessage => ({
    role: "user",
    index,
    content: [
      ...(text ? [{ type: "text", text }] : []),
      { type: "audio", audio: "", path: "a_000000000001.wav", attachment_id: "a_000000000001", name: "voice.webm", duration_s: 3.5 },
    ],
  });

  it("keeps run_start attachments on the run", () => {
    const s = voiceRun();
    expect(s.userText).toBeNull();
    expect(s.audio).toEqual([{ attachmentId: "a_000000000001", name: "voice.webm", durationS: 3.5, mime: "audio/webm" }]);
    // A later run without recordings starts clean.
    const next = applyRunEvent(settleRun(applyRunEvent(s, { type: "run_end", seq: 3, run_id: "r1" })), start(4, "r2", "text"));
    expect(next.audio).toEqual([]);
  });

  it("echoes a voice-only message until the server copy is loaded", () => {
    const s = voiceRun();
    const out = mergePersistedWithRun([user(0, "old")], s);
    expect(out.echoUserText).toBeNull();
    expect(out.echoAudio).toBe(s.audio);
    expect(out.messages).toHaveLength(1);
  });

  it("cuts after the persisted voice message (text + recording)", () => {
    const withText = mergePersistedWithRun([user(0, "old"), voiceMessage(1, "listen")], voiceRun("listen"));
    expect(withText.echoUserText).toBeNull();
    expect(withText.echoAudio).toEqual([]);
    expect(withText.messages.map((m) => m.index)).toEqual([0, 1]);
    const voiceOnly = mergePersistedWithRun([voiceMessage(0), assistant(1, "partial")], voiceRun());
    expect(voiceOnly.messages.map((m) => m.index)).toEqual([0]);
  });

  it("does not mistake an older message with the same text for the voice message", () => {
    const out = mergePersistedWithRun([user(0, "listen"), assistant(1, "x")], voiceRun("listen"));
    expect(out.echoUserText).toBe("listen");
    expect(out.echoAudio).toHaveLength(1);
    expect(out.messages).toHaveLength(2);
  });
});

describe("reconnectDelay", () => {
  it("backs off exponentially with a cap", () => {
    expect([0, 1, 2, 3, 4, 5, 9].map(reconnectDelay)).toEqual([250, 500, 1000, 2000, 4000, 5000, 5000]);
  });
});
