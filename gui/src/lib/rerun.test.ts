import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useRunActions, type RunActions } from "../hooks/useRunInsights";
import type { WireChat } from "./api";
import { CONTINUE_PROMPT } from "./runInsights";
import { ApiError, BusyError, createHttpSessionsApi, type RunEvent, type SessionsApi } from "./sessionsApi";
import { MockSessionsApi } from "./sessionsMock";
import { isMissingEndpoint, rerunErrorText } from "./rerun";

afterEach(() => {
  vi.unstubAllGlobals();
});

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

describe("rerun errors", () => {
  it("words failures for the user", () => {
    expect(rerunErrorText(new BusyError())).toMatch(/^Чат ещё работает/);
    expect(rerunErrorText(new ApiError(404, "message_not_found", "message_not_found"))).toMatch(/не найдено/);
    expect(rerunErrorText(new ApiError(404, "not_found", "not_found"))).toMatch(/обновите CodeAgents/);
    expect(rerunErrorText(new ApiError(400, "invalid_message", "bad"))).toBe("bad");
    expect(rerunErrorText(new Error("boom"))).toBe("boom");
    expect(isMissingEndpoint(new ApiError(404, "not_found", "not_found"))).toBe(true);
    expect(isMissingEndpoint(new ApiError(404, "message_not_found", "x"))).toBe(false);
  });

});

describe("HTTP client", () => {
  it("POSTs the rerun", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(json({ run_id: "r_1", chat_id: "c 1" }, 202));
    vi.stubGlobal("fetch", fetchMock);
    const api = createHttpSessionsApi("http://x/");
    expect(await api.rerunMessage("c 1", 3, { mode: "ask", model: "qwen3:8b" })).toEqual({
      run_id: "r_1",
      chat_id: "c 1",
    });
    const [rerunUrl, rerunInit] = fetchMock.mock.calls[0]!;
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(rerunInit.method).toBe("POST");
    expect(rerunUrl).toBe("http://x/chats/c%201/messages/3/rerun");
    expect(JSON.parse(rerunInit.body)).toEqual({ mode: "ask", model: "qwen3:8b" });
  });

  it("maps 409 to BusyError and keeps error codes", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(json({ error: "busy" }, 409))
        .mockResolvedValueOnce(json({ error: "message_not_found" }, 404)),
    );
    const api = createHttpSessionsApi("http://x");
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
  it("reruns text at the same index and replaces later replies", async () => {
    const api = new MockSessionsApi();
    const project = await api.createProject("/tmp/fixture");
    const chat = await api.createChat(project.id);
    api.startRun(chat.id, "Show the forecast");
    api.endRun(chat.id, "completed", "Old reply");
    await expect(api.rerunMessage(chat.id, 1)).rejects.toMatchObject({ status: 400 });
    await expect(api.rerunMessage(chat.id, 7)).rejects.toMatchObject({ code: "message_not_found" });

    await api.rerunMessage(chat.id, 0, { mode: "ask" });
    await expect(api.rerunMessage(chat.id, 0)).rejects.toBeInstanceOf(BusyError);
    expect((await api.loadChat(chat.id)).messages.map((m) => m.role)).toEqual(["user"]);
    api.endRun(chat.id, "completed", "New reply");
    expect((await drain(api, chat.id)).find((e) => e.type === "run_start"))
      .toMatchObject({ user_text: "Show the forecast", mode: "ask" });
    expect((await api.loadChat(chat.id)).messages[1]?.content).toEqual([{ type: "text", text: "New reply" }]);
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

  it.each(["minimal", "full_access"] as const)("uses %s for retry", async (selectedPermission) => {
    const rerunMessage = vi.fn().mockResolvedValue({ run_id: "r2", chat_id: "c1" });
    const p = probe({ rerunMessage }, { selectedPermission });
    await p.actions.retryLast();
    const opts = { mode: "agent", model: "auto", permission_level: selectedPermission };
    expect(rerunMessage).toHaveBeenCalledExactlyOnceWith("c1", 0, opts);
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
});
