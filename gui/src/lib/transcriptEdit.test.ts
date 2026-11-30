import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useRunActions, type RunActions } from "../hooks/useRunInsights";
import type { WireChat } from "./api";
import { CONTINUE_PROMPT } from "./runInsights";
import { ApiError, BusyError, createHttpSessionsApi, type RunEvent, type SessionsApi } from "./sessionsApi";
import { MockSessionsApi } from "./sessionsMock";
import {
  EMPTY_TRANSCRIPT_MESSAGE,
  isMissingEndpoint,
  rerunErrorText,
  submitTranscriptEdit,
  transcriptKeyAction,
} from "./transcriptEdit";

afterEach(() => {
  vi.unstubAllGlobals();
});

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

describe("submitTranscriptEdit", () => {
  const api = () => ({
    setTranscript: vi.fn().mockResolvedValue(undefined),
    rerunMessage: vi.fn().mockResolvedValue({ run_id: "r2", chat_id: "c1" }),
  });

  it("saves the trimmed text, reloads, then runs the message again", async () => {
    const a = api();
    const order: string[] = [];
    a.setTranscript.mockImplementation(async () => void order.push("patch"));
    const reload = vi.fn(async () => void order.push("reload"));
    a.rerunMessage.mockImplementation(async () => {
      order.push("rerun");
      return { run_id: "r2", chat_id: "c1" };
    });
    const started = await submitTranscriptEdit(
      { api: a, reload },
      { chatId: "c1", messageIndex: 2, attachmentId: "a_1", text: "  в Москве ", rerun: true, mode: "agent", model: "auto" },
    );
    expect(started).toEqual({ run_id: "r2", chat_id: "c1" });
    expect(a.setTranscript).toHaveBeenCalledWith("c1", 2, "в Москве", "a_1");
    expect(a.rerunMessage).toHaveBeenCalledWith("c1", 2, { mode: "agent", model: "auto" });
    expect(order).toEqual(["patch", "reload", "rerun"]);
  });

  it("only saves when asked to, and refuses an empty transcript", async () => {
    const a = api();
    expect(
      await submitTranscriptEdit({ api: a }, { chatId: "c1", messageIndex: 0, attachmentId: null, text: "x", rerun: false }),
    ).toBeNull();
    expect(a.rerunMessage).not.toHaveBeenCalled();
    await expect(
      submitTranscriptEdit({ api: a }, { chatId: "c1", messageIndex: 0, attachmentId: null, text: "  ", rerun: true }),
    ).rejects.toThrow(EMPTY_TRANSCRIPT_MESSAGE);
    expect(a.setTranscript).toHaveBeenCalledTimes(1);
  });

  it("does not run again when saving failed", async () => {
    const a = api();
    a.setTranscript.mockRejectedValue(new BusyError());
    await expect(
      submitTranscriptEdit({ api: a }, { chatId: "c1", messageIndex: 0, attachmentId: null, text: "x", rerun: true }),
    ).rejects.toBeInstanceOf(BusyError);
    expect(a.rerunMessage).not.toHaveBeenCalled();
  });
});

describe("errors and keys", () => {
  it("words failures for the user", () => {
    expect(rerunErrorText(new BusyError())).toMatch(/^Чат ещё работает/);
    expect(rerunErrorText(new ApiError(404, "message_not_found", "message_not_found"))).toMatch(/не найдено/);
    expect(rerunErrorText(new ApiError(404, "not_found", "not_found"))).toMatch(/обновите CodeAgents/);
    expect(rerunErrorText(new ApiError(400, "transcript must be a non-empty string", "bad"))).toBe("bad");
    expect(rerunErrorText(new Error("boom"))).toBe("boom");
    expect(isMissingEndpoint(new ApiError(404, "not_found", "not_found"))).toBe(true);
    expect(isMissingEndpoint(new ApiError(404, "message_not_found", "x"))).toBe(false);
  });

  it("maps editor keys", () => {
    expect(transcriptKeyAction({ key: "Enter", metaKey: true })).toBe("resend");
    expect(transcriptKeyAction({ key: "Enter", ctrlKey: true })).toBe("resend");
    expect(transcriptKeyAction({ key: "Enter" })).toBeNull(); // a newline
    expect(transcriptKeyAction({ key: "Escape" })).toBe("cancel");
    expect(transcriptKeyAction({ key: "Enter", metaKey: true, isComposing: true })).toBeNull();
  });
});

describe("HTTP client", () => {
  it("PATCHes the transcript and POSTs the rerun", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(json({ message: {} }))
      .mockResolvedValueOnce(json({ run_id: "r_1", chat_id: "c 1" }, 202));
    vi.stubGlobal("fetch", fetchMock);
    const api = createHttpSessionsApi("http://x/");
    await api.setTranscript("c 1", 3, "текст", "a_1");
    expect(await api.rerunMessage("c 1", 3, { mode: "ask", model: "qwen3:8b" })).toEqual({
      run_id: "r_1",
      chat_id: "c 1",
    });
    const [patchUrl, patchInit] = fetchMock.mock.calls[0]!;
    expect(patchUrl).toBe("http://x/chats/c%201/messages/3");
    expect(patchInit.method).toBe("PATCH");
    expect(JSON.parse(patchInit.body)).toEqual({ transcript: "текст", attachment_id: "a_1" });
    const [rerunUrl, rerunInit] = fetchMock.mock.calls[1]!;
    expect(rerunUrl).toBe("http://x/chats/c%201/messages/3/rerun");
    expect(JSON.parse(rerunInit.body)).toEqual({ mode: "ask", model: "qwen3:8b" });
  });

  it("maps 409 to BusyError and keeps error codes", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(json({ error: "busy" }, 409))
        .mockResolvedValueOnce(json({ error: "busy" }, 409))
        .mockResolvedValueOnce(json({ error: "message_not_found" }, 404)),
    );
    const api = createHttpSessionsApi("http://x");
    await expect(api.setTranscript("c", 0, "t")).rejects.toBeInstanceOf(BusyError);
    await expect(api.rerunMessage("c", 0)).rejects.toBeInstanceOf(BusyError);
    await expect(api.rerunMessage("c", 9)).rejects.toMatchObject({ status: 404, code: "message_not_found" });
  });
});

async function drain(api: MockSessionsApi, chatId: string): Promise<RunEvent[]> {
  const out: RunEvent[] = [];
  for await (const ev of api.events(chatId, 0, new AbortController().signal)) {
    out.push(ev);
    if (ev.type === "run_end" || ev.type === "idle") break;
  }
  return out;
}

describe("mock API", () => {
  it("corrects a voice transcript and reruns the message", async () => {
    const api = new MockSessionsApi();
    const project = await api.createProject("/tmp/p");
    const chat = await api.createChat(project.id);
    const att = await api.uploadAttachment(chat.id, {
      content_base64: btoa("x".repeat(400)),
      mime: "audio/webm",
      filename: "voice.webm",
    });
    api.startRun(chat.id, "", "agent", [att]);
    api.endRun(chat.id, "completed", "В масве? Не знаю.");
    await expect(api.setTranscript(chat.id, 1, "x")).rejects.toMatchObject({ status: 400 });
    await expect(api.setTranscript(chat.id, 7, "x")).rejects.toMatchObject({ code: "message_not_found" });

    await api.setTranscript(chat.id, 0, " погода в Москве ");
    let stored = await api.loadChat(chat.id);
    expect(stored.messages[0]!.content[0]).toMatchObject({
      audio: "погода в Москве",
      meta: { transcript_edited: true, transcript_original: "" },
    });

    await api.rerunMessage(chat.id, 0, { mode: "ask" });
    await expect(api.setTranscript(chat.id, 0, "y")).rejects.toBeInstanceOf(BusyError);
    stored = await api.loadChat(chat.id);
    expect(stored.messages.map((m) => m.role)).toEqual(["user"]);
    const events = await (async () => {
      api.endRun(chat.id, "completed", "Погода: +12");
      return drain(api, chat.id);
    })();
    const start = events.find((e) => e.type === "run_start")!;
    expect(start).toMatchObject({ user_text: "", mode: "ask" });
    expect(start.attachments).toEqual([
      expect.objectContaining({ attachment_id: att.attachment_id, transcript: "погода в Москве" }),
    ]);
    expect((await api.loadChat(chat.id)).messages.map((m) => m.role)).toEqual(["user", "assistant"]);
  });
});

describe("useRunActions", () => {
  const chat: WireChat = {
    id: "c1",
    meta: {},
    messages: [
      { role: "user", index: 0, content: [{ type: "text", text: "сделай отчёт" }] },
      { role: "assistant", index: 1, content: [{ type: "text", text: "Сейч" }] },
    ],
  };

  function probe(api: Partial<SessionsApi>, over: Record<string, unknown> = {}) {
    let actions: RunActions | null = null;
    const deps = {
      onStarted: vi.fn(),
      reload: vi.fn().mockResolvedValue(undefined),
      sendText: vi.fn().mockResolvedValue({ ok: true }),
    };
    function Probe() {
      actions = useRunActions({
        api: api as SessionsApi,
        chatId: "c1",
        chat,
        mode: "agent",
        model: "",
        selectedPermission: "default",
        ...deps,
        ...over,
      });
      return null;
    }
    renderToStaticMarkup(createElement(Probe));
    return { actions: actions!, ...deps };
  }

  it("«Повторить» reruns the last user message with the current mode and model", async () => {
    const rerunMessage = vi.fn().mockResolvedValue({ run_id: "r2", chat_id: "c1" });
    const p = probe({ rerunMessage });
    await p.actions.retryLast();
    expect(rerunMessage).toHaveBeenCalledWith("c1", 0, { mode: "agent", model: "auto", permission_level: "default" });
    expect(p.onStarted).toHaveBeenCalledWith("c1");
    expect(p.reload).toHaveBeenCalled();
    expect(p.sendText).not.toHaveBeenCalled();
  });

  it.each(["minimal", "full_access"] as const)("uses %s for retry and transcript rerun", async (selectedPermission) => {
    const setTranscript = vi.fn().mockResolvedValue(undefined);
    const rerunMessage = vi.fn().mockResolvedValue({ run_id: "r2", chat_id: "c1" });
    const p = probe({ setTranscript, rerunMessage }, { selectedPermission });
    await p.actions.retryLast();
    await p.actions.submitTranscript({ messageIndex: 0, attachmentId: "a_1", text: "corrected", rerun: true });
    const opts = { mode: "agent", model: "auto", permission_level: selectedPermission };
    expect(rerunMessage).toHaveBeenNthCalledWith(1, "c1", 0, opts);
    expect(rerunMessage).toHaveBeenNthCalledWith(2, "c1", 0, opts);
  });

  it("falls back to sending the text again on an older server", async () => {
    const rerunMessage = vi.fn().mockRejectedValue(new ApiError(404, "not_found", "not_found"));
    const p = probe({ rerunMessage });
    await p.actions.retryLast();
    expect(p.sendText).toHaveBeenCalledWith("сделай отчёт");
    expect(p.onStarted).not.toHaveBeenCalled();
  });

  it("surfaces a busy chat instead of sending twice", async () => {
    const p = probe({ rerunMessage: vi.fn().mockRejectedValue(new BusyError()) });
    await expect(p.actions.retryLast()).rejects.toBeInstanceOf(BusyError);
    expect(p.sendText).not.toHaveBeenCalled();
  });

  it("«Продолжить» sends the continue prompt", async () => {
    const p = probe({});
    await p.actions.continueRun();
    expect(p.sendText).toHaveBeenCalledWith(CONTINUE_PROMPT);
  });

  it("the transcript editor saves, then reruns and follows the run", async () => {
    const setTranscript = vi.fn().mockResolvedValue(undefined);
    const rerunMessage = vi.fn().mockResolvedValue({ run_id: "r3", chat_id: "c1" });
    const p = probe({ setTranscript, rerunMessage }, { model: "qwen3:8b" });
    await p.actions.submitTranscript({ messageIndex: 0, attachmentId: "a_1", text: "в Москве", rerun: true });
    expect(setTranscript).toHaveBeenCalledWith("c1", 0, "в Москве", "a_1");
    expect(rerunMessage).toHaveBeenCalledWith("c1", 0, { mode: "agent", model: "qwen3:8b", permission_level: "default" });
    expect(p.onStarted).toHaveBeenCalledWith("c1");

    const q = probe({ setTranscript, rerunMessage: vi.fn() });
    await q.actions.submitTranscript({ messageIndex: 0, attachmentId: null, text: "x", rerun: false });
    expect(q.onStarted).not.toHaveBeenCalled();
    expect(q.reload).toHaveBeenCalled();
  });
});
