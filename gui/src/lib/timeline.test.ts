import { describe, expect, it } from "vitest";
import {
  appendStreamRow,
  audioRefsFromAttachments,
  blockPreview,
  contextUsageFromRow,
  extractDiffSummary,
  pendingToolFromItem,
  summarizeToolArgs,
  wireMessagesToTimeline,
} from "./timeline";
import type { WireMessage } from "./api";

describe("voice transcripts and auto routing", () => {
  it("shows the transcript of a persisted recording", () => {
    const [item] = wireMessagesToTimeline([
      {
        role: "user",
        index: 0,
        content: [{ type: "audio", audio: "Найди погоду", path: "a_1.wav", attachment_id: "a_000000000001" }],
      },
    ]);
    expect(item).toMatchObject({ kind: "message", text: "", audio: [{ transcript: "Найди погоду" }] });
    expect(audioRefsFromAttachments([{ attachment_id: "a_1", transcript: "привет" }])[0]?.transcript).toBe("привет");
  });

  it("adds live transcript rows and the router's reason", () => {
    let items = appendStreamRow([], { type: "transcript", text: "Найди погоду", engine: "qwen3-asr" });
    items = appendStreamRow(items, {
      type: "model_info",
      model: "gemma4:31b",
      auto: true,
      reason: "general question: «погоду»",
    });
    expect(items).toMatchObject([
      { kind: "transcript", text: "Найди погоду", engine: "qwen3-asr" },
      { kind: "model", model: "gemma4:31b", auto: true, reason: "general question: «погоду»" },
    ]);
    const [plain] = appendStreamRow([], { type: "model_info", model: "m" });
    expect(plain).toEqual({ id: "model-0", kind: "model", model: "m" });
  });
});

describe("audio in user messages", () => {
  const audioBlock = {
    type: "audio",
    audio: "",
    path: "a_0123456789ab.wav",
    attachment_id: "a_0123456789ab",
    name: "voice.webm",
    duration_s: 4.25,
    mime: "audio/webm",
  };

  it("renders persisted recordings as players, after the text", () => {
    const items = wireMessagesToTimeline([
      { role: "user", index: 0, content: [{ type: "text", text: "what's this?" }, audioBlock] },
    ]);
    expect(items).toHaveLength(1);
    expect(items[0]).toMatchObject({
      kind: "message",
      text: "what's this?",
      attachments: [],
      audio: [{ attachmentId: "a_0123456789ab", name: "voice.webm", durationS: 4.25, mime: "audio/webm" }],
    });
  });

  it("keeps voice-only messages (no text) and legacy inline audio text", () => {
    const [voiceOnly] = wireMessagesToTimeline([{ role: "user", index: 0, content: [audioBlock] }]);
    expect(voiceOnly).toMatchObject({ kind: "message", text: "", audio: [{ attachmentId: "a_0123456789ab" }] });
    const [legacy] = wireMessagesToTimeline([
      { role: "user", index: 0, content: [{ type: "audio", audio: "transcribed words" }] },
    ]);
    expect(legacy).toMatchObject({ text: "transcribed words" });
    expect(legacy).not.toHaveProperty("audio");
  });

  it("shows workspace audio (no attachment id) as a chip named after its file", () => {
    const [item] = wireMessagesToTimeline([
      { role: "user", index: 0, content: [{ type: "audio", audio: "", path: ".codeagents/uploads/q.wav", base: "workspace" }] },
    ]);
    expect(item).toMatchObject({ audio: [{ attachmentId: null, name: "q.wav", durationS: null }] });
  });

  it("gives recordings no preview text (so run echoes match the persisted message)", () => {
    expect(blockPreview(audioBlock).text).toBe("");
    expect(blockPreview({ type: "audio", audio: "old" }).text).toBe("old");
  });

  it("parses run_start attachments", () => {
    expect(
      audioRefsFromAttachments([
        { attachment_id: "a_1", kind: "audio", name: "v.webm", mime: "audio/webm", bytes: 10, duration_s: 3 },
        { attachment_id: "", kind: "audio" },
        { attachment_id: "a_2", kind: "image" },
        "junk",
      ]),
    ).toEqual([{ attachmentId: "a_1", name: "v.webm", durationS: 3, mime: "audio/webm" }]);
    expect(audioRefsFromAttachments(undefined)).toEqual([]);
  });
});

describe("wireMessagesToTimeline", () => {
  it("splits assistant thinking and text into separate timeline items", () => {
    const messages: WireMessage[] = [
      {
        role: "assistant",
        index: 0,
        content: [
          { type: "thinking", thinking: "Let me check..." },
          { type: "text", text: "Final answer" },
        ],
      },
    ];
    const items = wireMessagesToTimeline(messages);
    expect(items).toHaveLength(2);
    expect(items[0]).toMatchObject({ kind: "thinking", content: "Let me check..." });
    expect(items[1]).toMatchObject({
      kind: "message",
      role: "assistant",
      text: "Final answer",
    });
  });

  it("extracts message text and attachments", () => {
    const messages: WireMessage[] = [
      {
        role: "user",
        index: 0,
        content: [
          { type: "text", text: "hello" },
          { type: "file", file: { path: ".codeagents/uploads/a.txt" } },
        ],
      },
    ];
    expect(wireMessagesToTimeline(messages)[0]).toMatchObject({
      kind: "message",
      text: "hello",
      attachments: [".codeagents/uploads/a.txt"],
    });
  });

  it("tags user messages with their per-message mode from chat meta", () => {
    const messages: WireMessage[] = [
      { role: "user", index: 0, content: [{ type: "text", text: "first" }] },
      { role: "user", index: 2, content: [{ type: "text", text: "second" }] },
    ];
    const items = wireMessagesToTimeline(messages, {
      message_modes: { "0": "ask", "2": "plan" },
    });
    expect(items[0]).toMatchObject({ kind: "message", text: "first", mode: "ask" });
    expect(items[1]).toMatchObject({ kind: "message", text: "second", mode: "plan" });
  });

  it("pairs assistant function_call with the function-role result into a tool card", () => {
    const messages: WireMessage[] = [
      {
        role: "assistant",
        index: 0,
        content: [
          {
            type: "function_call",
            function_call: {
              id: "call_1",
              name: "read_file",
              arguments: '{"path":"README.md"}',
            },
          },
        ],
      },
      {
        role: "function",
        index: 1,
        // BaseMessage carries name/function_call_id at the top level.
        name: "read_file",
        function_call_id: "call_1",
        content: [{ type: "function", function: "file contents here" }],
      } as unknown as WireMessage,
    ];
    const items = wireMessagesToTimeline(messages);
    expect(items).toHaveLength(1);
    expect(items[0]).toMatchObject({
      kind: "tool",
      name: "read_file",
      status: "done",
      args: '{"path":"README.md"}',
      output: "file contents here",
    });
  });

  it("pairs repeated tool names in order after an out-of-order result with an exact ID", () => {
    const ids = ["first", "second", "third"];
    const messages: WireMessage[] = [{
      role: "assistant", index: 0,
      content: ids.map((id) => ({ type: "function_call", function_call: { name: "read_file", id } })),
    }];
    for (const [index, id] of ["second", "unknown", null].entries()) {
      messages.push({
        role: "function", name: "read_file", index: index + 1, function_call_id: id,
        content: [{ type: "function", function: String(index) }],
      });
    }
    expect(wireMessagesToTimeline(messages)).toMatchObject([
      { kind: "tool", output: "1" }, { kind: "tool", output: "0" }, { kind: "tool", output: "2" },
    ]);
  });

  it("pairs by name when function_call_id is missing", () => {
    const messages: WireMessage[] = [
      {
        role: "assistant",
        index: 0,
        content: [
          {
            type: "function_call",
            function_call: { name: "ls", arguments: '{"path":"."}' },
          },
        ],
      },
      {
        role: "function",
        index: 1,
        name: "ls",
        content: [{ type: "function", function: "a\nb\nc" }],
      } as unknown as WireMessage,
    ];
    const items = wireMessagesToTimeline(messages);
    expect(items).toHaveLength(1);
    expect(items[0]).toMatchObject({
      kind: "tool",
      name: "ls",
      status: "done",
      output: "a\nb\nc",
    });
  });
});

describe("appendStreamRow", () => {
  it("groups tool start, delta, call and result", () => {
    let items = appendStreamRow([], { type: "tool_call_start", name: "shell", index: 0 }, 10);
    items = appendStreamRow(items, { type: "tool_call_delta", name: "shell", delta: "ls" }, 20);
    items = appendStreamRow(items, { type: "tool_call", name: "shell", arguments: "{\"cmd\":\"ls\"}" }, 30);
    items = appendStreamRow(items, { type: "tool_result", name: "shell", result: "ok" }, 40);
    expect(items).toHaveLength(1);
    expect(items[0]).toMatchObject({
      kind: "tool",
      name: "shell",
      status: "done",
      deltas: "ls",
      output: "ok",
    });
  });

  it("updates one progress notice instead of stacking a row per tick", () => {
    let items = appendStreamRow([], { type: "notice", level: "info", message: "Модель пишет… 0:30", progress: true });
    items = appendStreamRow(items, { type: "notice", level: "info", message: "Модель пишет… 1:30", progress: true });
    expect(items).toHaveLength(1);
    expect(items[0]).toMatchObject({ kind: "notice", message: "Модель пишет… 1:30", progress: true });
    items = appendStreamRow(items, { type: "notice", level: "warn", message: "Slow" });
    items = appendStreamRow(items, { type: "notice", level: "info", message: "Модель пишет… 0:30", progress: true });
    expect(items.map((i) => (i.kind === "notice" ? i.message : i.kind))).toEqual([
      "Модель пишет… 1:30",
      "Slow",
      "Модель пишет… 0:30",
    ]);
  });

  it("appends terminal output", () => {
    const items = appendStreamRow([], {
      type: "terminal_output",
      session_id: "s",
      chunk: "line",
    });
    expect(items[0]).toMatchObject({ kind: "terminal", sessionId: "s", chunk: "line" });
  });
});

describe("contextUsageFromRow", () => {
  it("parses a context_usage row", () => {
    const usage = contextUsageFromRow({
      type: "context_usage",
      prompt_tokens: 120,
      completion_tokens: 30,
      total_tokens: 150,
      context_window: 8192,
    });
    expect(usage).toEqual({
      prompt_tokens: 120,
      completion_tokens: 30,
      total_tokens: 150,
      context_window: 8192,
    });
  });

  it("returns null for unrelated rows", () => {
    expect(contextUsageFromRow({ type: "delta", content: "x" })).toBeNull();
  });

  it("does not push context_usage into the timeline", () => {
    const items = appendStreamRow(
      [],
      { type: "context_usage", prompt_tokens: 1, total_tokens: 2, context_window: 8 },
    );
    expect(items).toHaveLength(0);
  });
});

describe("appendStreamRow tool streaming", () => {
  it("creates a separate tool card for every tool_call_start (no cross-turn dedup)", () => {
    let items = appendStreamRow([], { type: "tool_call_start", index: 0, name: "ls" });
    items = appendStreamRow(items, {
      type: "tool_result",
      name: "ls",
      result: '{"entries":[]}',
    });
    items = appendStreamRow(items, {
      type: "tool_call_start",
      index: 0,
      name: "create_plan",
    });
    const tools = items.filter((it) => it.kind === "tool");
    expect(tools.map((t) => (t.kind === "tool" ? t.name : ""))).toEqual([
      "ls",
      "create_plan",
    ]);
    expect(tools[1]).toMatchObject({ status: "running" });
  });

  it("marks tool result as error when payload looks like a rejection", () => {
    let items = appendStreamRow([], {
      type: "tool_call_start",
      index: 0,
      name: "create_plan",
    });
    items = appendStreamRow(items, {
      type: "tool_result",
      name: "create_plan",
      result:
        '{"error":"invalid_tool_arguments","status":"rejected_invalid_arguments"}',
    });
    const tool = items.find((it) => it.kind === "tool");
    expect(tool && tool.kind === "tool" ? tool.status : "").toBe("error");
  });
});

describe("wireMessagesToTimeline error detection", () => {
  it("paints persisted failed tool result with error status", () => {
    const messages: WireMessage[] = [
      {
        role: "assistant",
        index: 0,
        content: [
          {
            type: "function_call",
            function_call: { id: "c1", name: "create_plan", arguments: "{}" },
          },
        ],
      },
      {
        role: "function",
        index: 1,
        name: "create_plan",
        function_call_id: "c1",
        content: [
          {
            type: "function",
            function:
              '{"error":"invalid_tool_arguments","status":"rejected_invalid_arguments"}',
          },
        ],
      } as WireMessage,
    ];
    const items = wireMessagesToTimeline(messages);
    const tool = items.find((it) => it.kind === "tool");
    expect(tool && tool.kind === "tool" ? tool.status : "").toBe("error");
  });
});

describe("summarizeToolArgs", () => {
  it("picks command field when present", () => {
    expect(summarizeToolArgs("shell", '{"command":"git status"}')).toBe(
      "git status",
    );
  });

  it("falls back to first key for unknown shapes", () => {
    expect(summarizeToolArgs("custom", '{"foo":42}')).toBe("foo: 42");
  });

  it("returns trimmed raw text for non-JSON args", () => {
    expect(summarizeToolArgs("custom", "  hello  world  ")).toBe("hello world");
  });
});

describe("extractDiffSummary", () => {
  it("counts diff lines", () => {
    const diff = extractDiffSummary(
      "edit",
      ["--- a/x", "+++ b/x", "@@ -1 +1 @@", "-old", "+new"].join("\n"),
    );
    expect(diff).toMatchObject({ added: 1, removed: 1 });
  });
});

describe("tool_pending", () => {
  it("turns the announced running call into the pending card", () => {
    let items = appendStreamRow([], { type: "tool_call_start", name: "shell", index: 0 }, 1);
    items = appendStreamRow(items, { type: "tool_call", name: "shell", arguments: '{"command":"ls"}' }, 2);
    items = appendStreamRow(
      items,
      {
        type: "tool_pending",
        name: "shell",
        arguments: '{"command":"ls"}',
        decision_id: "d1",
        warning: "w",
      },
      3,
    );
    expect(items).toHaveLength(1);
    expect(items[0]).toMatchObject({ kind: "tool", status: "pending", decisionId: "d1", warning: "w" });
  });

  it("attaches the reason and result to the requested call among same-name fetches", () => {
    const name = "web_fetch";
    let items = appendStreamRow([], { type: "tool_call_start", name, index: 0 });
    items = appendStreamRow(items, { type: "tool_call_start", name, index: 1 });
    items = appendStreamRow(items, { type: "tool_call", name, _id: "a", arguments: '{"url":"a"}' });
    items = appendStreamRow(items, { type: "tool_call", name, _id: "b", arguments: '{"url":"b"}' });
    items = appendStreamRow(items, {
      type: "tool_pending", name, _id: "a", decision_id: "once", arguments: '{"url":"a"}',
      warning: "Verify recipient",
    });
    expect(items).toHaveLength(2);
    expect(pendingToolFromItem(items[0]!)).toMatchObject({
      decision_id: "once", arguments: '{"url":"a"}', warning: "Verify recipient", remember_supported: false,
    });
    expect(items[1]).toMatchObject({ callId: "b", args: '{"url":"b"}', status: "running" });
    items = appendStreamRow(items, { type: "tool_result", name, _id: "a", result: '{"status":"rejected_by_user"}' });
    expect(items[0]).toMatchObject({ callId: "a", status: "error" });
    expect(items[1]).toMatchObject({ callId: "b", status: "running" });
  });

  it("keeps the server's remember offer for the permission dialog", () => {
    let items = appendStreamRow([], { type: "tool_call", name: "bash", arguments: '{"command":"ls"}' }, 1);
    items = appendStreamRow(
      items,
      {
        type: "tool_pending",
        name: "bash",
        arguments: '{"command":"ls"}',
        decision_id: "d3",
        remember_supported: true,
        remember_pattern: "ls *",
      },
      2,
    );
    expect(pendingToolFromItem(items[0]!)).toMatchObject({
      decision_id: "d3",
      remember_supported: true,
      remember_pattern: "ls *",
    });
    const plain = appendStreamRow([], { type: "tool_pending", name: "x", arguments: "{}", decision_id: "d4" }, 1);
    expect(pendingToolFromItem(plain[0]!)).toMatchObject({ remember_supported: false, remember_pattern: null });
  });

  it("adds a standalone pending card when no call was announced", () => {
    const items = appendStreamRow(
      [],
      { type: "tool_pending", name: "shell", arguments: "{}", decision_id: "d2" },
      1,
    );
    expect(items[0]).toMatchObject({ id: "pending-d2", status: "pending" });
  });
});
