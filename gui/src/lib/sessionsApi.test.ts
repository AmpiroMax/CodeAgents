import { afterEach, describe, expect, it, vi } from "vitest";
import {
  BusyError,
  createHttpSessionsApi,
  normalizeProject,
  normalizeSummary,
  parseSessionsEvent,
} from "./sessionsApi";

function ndjson(rows: unknown[]): Response {
  const body = rows.map((r) => JSON.stringify(r)).join("\n") + "\n";
  return new Response(body, { status: 200, headers: { "Content-Type": "application/x-ndjson" } });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("normalisation", () => {
  it("fills defaults for legacy /chats items", () => {
    expect(normalizeSummary({ id: "c1", title: "Old", message_count: 3 })).toEqual({
      id: "c1",
      project_id: null,
      title: "Old",
      updated_at: "",
      status: "idle",
      mode: "agent",
      last_model: null,
      inbox_unread: 0,
    });
    expect(normalizeSummary({ title: "no id" })).toBeNull();
  });

  it("keeps v2 fields and rejects unknown enum values", () => {
    const s = normalizeSummary({
      id: "c2",
      project_id: "p1",
      title: "T",
      updated_at: "2026-01-01T00:00:00Z",
      status: "awaiting_approval",
      mode: "research",
      last_model: "qwen",
      inbox_unread: 2,
    });
    expect(s).toMatchObject({ status: "awaiting_approval", mode: "research", inbox_unread: 2 });
    expect(normalizeSummary({ id: "x", status: "zombie", mode: "yolo" })).toMatchObject({
      status: "idle",
      mode: "agent",
    });
  });

  it("names projects after their folder by default", () => {
    expect(normalizeProject({ id: "p", root: "/work/toy-games/" })?.name).toBe("toy-games");
  });

  it("parses /sessions/stream rows", () => {
    expect(parseSessionsEvent({ type: "session_status", chat_id: "c", project_id: "p", status: "running" })).toEqual({
      type: "session_status",
      chat_id: "c",
      project_id: "p",
      status: "running",
    });
    expect(parseSessionsEvent({ type: "inbox", chat_id: "c", from_chat_id: "d", preview: "hi" })).toMatchObject({
      type: "inbox",
    });
    expect(parseSessionsEvent({ type: "session_status" })).toBeNull();
    expect(parseSessionsEvent({ type: "something_new", chat_id: "c" })).toBeNull();
  });
});

describe("HTTP client", () => {
  it("POSTs messages and maps 409 to BusyError", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ run_id: "r1", chat_id: "c1" }), { status: 202 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ error: "busy" }), { status: 409 }));
    vi.stubGlobal("fetch", fetchMock);
    const api = createHttpSessionsApi("http://h");
    await expect(api.sendMessage("c1", { text: "hi", mode: "plan" })).resolves.toEqual({
      run_id: "r1",
      chat_id: "c1",
    });
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("http://h/chats/c1/messages");
    expect(JSON.parse(String(init.body))).toEqual({ text: "hi", mode: "plan" });
    await expect(api.sendMessage("c1", { text: "again" })).rejects.toBeInstanceOf(BusyError);
  });

  it("streams events with the after cursor", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      ndjson([
        { type: "delta", seq: 8, run_id: "r", content: "x" },
        { type: "run_end", seq: 9, run_id: "r", status: "completed" },
      ]),
    );
    vi.stubGlobal("fetch", fetchMock);
    const api = createHttpSessionsApi("");
    const seen: number[] = [];
    for await (const ev of api.events("a b", 7, new AbortController().signal)) seen.push(ev.seq ?? -1);
    expect(fetchMock.mock.calls[0]![0]).toBe("/chats/a%20b/events?after=7");
    expect(seen).toEqual([8, 9]);
  });

  it("announces an open sessions stream with a synthetic ping and drops unknown rows", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        ndjson([
          { type: "weird" },
          { type: "chat_updated", chat_id: "c", project_id: "p", title: "New title" },
        ]),
      ),
    );
    const api = createHttpSessionsApi("");
    const types: string[] = [];
    for await (const ev of api.sessionsStream(new AbortController().signal)) types.push(ev.type);
    expect(types).toEqual(["ping", "chat_updated"]);
  });

  it("lists unassigned chats via project_id=none and surfaces JSON errors", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ chats: [{ id: "x", title: "X" }] })))
      .mockResolvedValueOnce(new Response(JSON.stringify({ error: "root does not exist" }), { status: 400 }));
    vi.stubGlobal("fetch", fetchMock);
    const api = createHttpSessionsApi("");
    expect((await api.listUnassignedChats()).map((c) => c.id)).toEqual(["x"]);
    expect(fetchMock.mock.calls[0]![0]).toBe("/chats?project_id=none");
    await expect(api.createProject("/nope")).rejects.toThrow("root does not exist");
  });
});
