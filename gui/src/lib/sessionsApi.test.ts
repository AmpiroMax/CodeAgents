import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  BusyError,
  createHttpSessionsApi,
  isChatNotFound,
  normalizeProject,
  normalizeSummary,
  parseSessionsEvent,
} from "./sessionsApi";
import { MockSessionsApi } from "./sessionsMock";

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

describe("HTTP client — deleted chats", () => {
  it("keeps the 404 of GET /chats/{id} and of its event stream recognisable", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(async () => new Response(JSON.stringify({ error: "chat_not_found" }), { status: 404 })),
    );
    const api = createHttpSessionsApi("");
    const load = await api.loadChat("gone").catch((e: unknown) => e);
    expect(load).toBeInstanceOf(ApiError);
    expect(isChatNotFound(load)).toBe(true);
    expect((load as ApiError).message).toBe("chat_not_found");
    const stream = (async () => {
      for await (const ev of api.events("gone", 0, new AbortController().signal)) void ev;
    })().catch((e: unknown) => e);
    expect(isChatNotFound(await stream)).toBe(true);
    expect(isChatNotFound(new Error("chat_not_found"))).toBe(false);
    expect(isChatNotFound(new ApiError(500, "", "boom"))).toBe(false);
  });

  it("reports chats deleted in the mock as not found too", async () => {
    const mock = new MockSessionsApi();
    const project = await mock.createProject("/p");
    const id = (await mock.createChat(project.id)).id;
    await mock.deleteChat(id);
    expect(isChatNotFound(await mock.loadChat(id).catch((e: unknown) => e))).toBe(true);
  });
});

describe("HTTP client — audio and models", () => {
  const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

  it("uploads a recording and sends it as an attachment id", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        json({ attachment_id: "a_0123456789ab", kind: "audio", name: "voice.webm", mime: "audio/webm", bytes: 9, duration_s: 2.5 }),
      )
      .mockResolvedValueOnce(json({ run_id: "r1", chat_id: "c1" }, 202));
    vi.stubGlobal("fetch", fetchMock);
    const api = createHttpSessionsApi("http://h");
    const att = await api.uploadAttachment("c1", {
      content_base64: "data:audio/webm;codecs=opus;base64,AAAA",
      filename: "voice.webm",
      mime: "audio/webm",
    });
    expect(att).toEqual({
      attachment_id: "a_0123456789ab",
      kind: "audio",
      name: "voice.webm",
      mime: "audio/webm",
      bytes: 9,
      duration_s: 2.5,
    });
    expect(fetchMock.mock.calls[0]![0]).toBe("http://h/chats/c1/attachments");
    await api.sendMessage("c1", { text: "", mode: "ask", model: "gemma4:e4b", attachments: [att.attachment_id] });
    expect(JSON.parse(String((fetchMock.mock.calls[1] as [string, RequestInit])[1].body))).toEqual({
      text: "",
      mode: "ask",
      model: "gemma4:e4b",
      attachments: ["a_0123456789ab"],
    });
    expect(api.attachmentUrl("c 1", "a_0123456789ab")).toBe("http://h/chats/c%201/attachments/a_0123456789ab");
  });

  it("maps upload and transcription failures to ApiError with code and message", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(json({ error: "recording is too short (0.2 s; minimum 0.5 s)" }, 400))
        .mockResolvedValueOnce(json({ error: "no_audio_model", message: "No model can listen." }, 503)),
    );
    const api = createHttpSessionsApi("");
    const upload = await api.uploadAttachment("c", { content_base64: "AAAA" }).catch((e: unknown) => e);
    expect(upload).toBeInstanceOf(ApiError);
    expect((upload as ApiError).message).toContain("too short");
    const err = await api.transcribe({ content_base64: "AAAA" }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err).toMatchObject({ status: 503, code: "no_audio_model", message: "No model can listen." });
  });

  it("reads transcription results, audio caps, models and providers", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(json({ text: "hello", model: "gemma4:e4b", duration_s: 1.2 }))
      .mockResolvedValueOnce(
        json({ models: [{ key: "listen", name: "gemma4:e4b", provider: "default", can_listen: true, max_clip_s: 30, source: "x" }], transcribe_model: "gemma4:e4b" }),
      )
      .mockResolvedValueOnce(json({ models: [{ key: "general", name: "gemma4:31b", provider: "default", locality: "local" }] }))
      .mockResolvedValueOnce(json({ providers: [{ id: "default", kind: "openai_compat", base_url: "u", locality: "local", default: true, healthy: true }] }));
    vi.stubGlobal("fetch", fetchMock);
    const api = createHttpSessionsApi("");
    expect(await api.transcribe({ content_base64: "AAAA", model: "listen" })).toEqual({
      text: "hello",
      model: "gemma4:e4b",
      duration_s: 1.2,
    });
    expect((await api.audioModels("gemma4:e4b")).models[0]?.can_listen).toBe(true);
    expect(fetchMock.mock.calls[1]![0]).toBe("/audio/models?model=gemma4%3Ae4b");
    expect((await api.listModels())[0]).toMatchObject({ key: "general", provider: "default" });
    expect((await api.listProviders(true))[0]).toMatchObject({ id: "default", healthy: true });
    expect(fetchMock.mock.calls[3]![0]).toBe("/providers?health=1");
  });
});
