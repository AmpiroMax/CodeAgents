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
import { authFetch } from "./auth";
import { MockSessionsApi } from "./sessionsMock";

function ndjson(rows: unknown[]): Response {
  const body = rows.map((r) => JSON.stringify(r)).join("\n") + "\n";
  return new Response(body, { status: 200, headers: { "Content-Type": "application/x-ndjson" } });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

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
    expect(s).toMatchObject({ status: "awaiting_approval", mode: "ask", inbox_unread: 2 });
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
  it("loads the exact reasoning levels and saves the selection before sending", async () => {
    let completeSave!: (response: Response) => void;
    const pendingSave = new Promise<Response>((resolve) => { completeSave = resolve; });
    const options = { key: "code", levels: ["none", "low", "xhigh"], default: "low" };
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(json(options))
      .mockReturnValueOnce(pendingSave)
      .mockResolvedValueOnce(json({ run_id: "r1", chat_id: "c1" }, 202));
    vi.stubGlobal("fetch", fetchMock);
    const api = createHttpSessionsApi("");
    await expect(api.reasoningOptions("qwen:next")).resolves.toEqual(options);
    const save = api.setReasoningEffort("c1", "code", "xhigh");
    const send = api.sendMessage("c1", { text: "Fixture." });
    await Promise.resolve();
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock.mock.calls[0]![0]).toBe("/models/reasoning?model=qwen%3Anext");
    expect(fetchMock.mock.calls[1]![0]).toBe("/chats/c1/reasoning");
    expect(JSON.parse(fetchMock.mock.calls[1]![1].body)).toEqual({ model: "code", reasoning_effort: "xhigh" });
    completeSave(json({ key: "code", reasoning_effort: "xhigh" }));
    await save;
    await expect(send).resolves.toEqual({ run_id: "r1", chat_id: "c1" });
  });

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
    expect((await api.listChats(null)).map((c) => c.id)).toEqual(["x"]);
    expect(fetchMock.mock.calls[0]![0]).toBe("/chats?view=summary&project_id=none");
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
  it("POSTs the selected profile key to the inference start endpoint", async () => {
    const fetchMock = vi.fn().mockResolvedValue(json({ started: true }));
    vi.stubGlobal("fetch", fetchMock);
    const api = createHttpSessionsApi("http://h/api/");
    await expect(api.startLocalModel("qwen35_parallel")).resolves.toBeUndefined();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("http://h/api/inference/start");
    expect(init.method).toBe("POST");
    expect(new Headers(init.headers).get("Content-Type")).toBe("application/json");
    expect(JSON.parse(String(init.body))).toEqual({ model: "qwen35_parallel" });
  });

  it("rejects a successful HTTP response when the model failed to start", async () => {
    vi.stubGlobal("fetch", vi.fn()
      .mockResolvedValueOnce(json({ started: false, error: "Executable not found: llama-server" }))
      .mockResolvedValueOnce(json({ started: false })));
    const api = createHttpSessionsApi("");
    await expect(api.startLocalModel("omni")).rejects.toThrow("Executable not found: llama-server");
    await expect(api.startLocalModel("omni")).rejects.toThrow("Model failed to start.");
  });

  it("stops the named profile and surfaces an unsuccessful stop", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(json({ stopped: true }))
      .mockResolvedValueOnce(json({ stopped: false }));
    vi.stubGlobal("fetch", fetchMock);
    const api = createHttpSessionsApi("http://h/api/");
    await expect(api.stopLocalModel("gemma4_llamacpp")).resolves.toBeUndefined();
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("http://h/api/inference/stop");
    expect(init.method).toBe("POST");
    expect(new Headers(init.headers).get("Content-Type")).toBe("application/json");
    expect(JSON.parse(String(init.body))).toEqual({ model: "gemma4_llamacpp" });
    await expect(api.stopLocalModel("gemma4_llamacpp")).rejects.toThrow("was not stopped");
  });

  it("enables local start only for an explicit boolean provider capability", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json({ providers: [
      { id: "managed", can_start_local: true, active_model: "gemma4_llamacpp" },
      { id: "disabled", can_start_local: false, active_model: null },
      { id: "legacy" },
      { id: "malformed", can_start_local: "true" },
    ] })));
    const providers = await createHttpSessionsApi("").listProviders();
    expect(providers.map((p) => [p.id, p.canStartLocal])).toEqual([
      ["managed", true], ["disabled", undefined], ["legacy", undefined], ["malformed", undefined],
    ]);
    expect(providers.map((p) => p.activeModel)).toEqual(["gemma4_llamacpp", null, undefined, undefined]);
  });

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

it("sends after and cancels by the id from the queue receipt", async () => {
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(json({ run_id: "queued", chat_id: "one", queued: true }, 202))
    .mockResolvedValueOnce(json({ cancelled: true }));
  vi.stubGlobal("fetch", fetchMock);
  const api = createHttpSessionsApi("http://h");
  const receipt = await api.sendMessage("one", { text: "later", when_busy: "after" });
  expect(receipt.queued).toBe(true);
  expect(await api.cancelRun("one", receipt.run_id)).toBe(true);
  expect(fetchMock.mock.calls.map(([url, init]) => [url, JSON.parse(init.body)])).toEqual([
    ["http://h/chats/one/messages", { text: "later", when_busy: "after" }],
    ["http://h/chats/one/cancel", { run_id: "queued" }],
  ]);
});

it.each(["./снимки/мой график.png", "/workspace/мой график #1+%.png"])(
  "fetches workspace image %s with header auth and a single encoded path",
  async (path) => {
    const fetchMock = vi.fn().mockResolvedValue(new Response("image", {
      headers: { "Content-Type": "image/png" },
    }));
    vi.stubGlobal("fetch", authFetch(fetchMock, "http://local/api", "test-secret", "http://local"));
    const signal = new AbortController().signal;
    const blob = await createHttpSessionsApi("http://local/api/").fetchWorkspaceImage("chat/id", path, signal);
    expect(blob.type).toBe("image/png");
    const [input, options] = fetchMock.mock.calls[0];
    const url = new URL(input);
    expect(url.pathname).toBe("/api/chats/chat%2Fid/workspace-image");
    expect([...url.searchParams]).toEqual([["path", path]]);
    expect(options).toMatchObject({ method: "GET", signal, redirect: "error" });
    expect(options.headers.get("Authorization")).toBe("Bearer test-secret");
  },
);
