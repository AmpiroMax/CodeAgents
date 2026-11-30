import { describe, expect, it, vi } from "vitest";
import { buildToolsMenu } from "../components/paletteMenus";
import { hydrateModes, MODE_COLORS } from "./modeColors";
import { applyRunEvent, initialRunState } from "./runState";
import { MODE_LABELS, normalizeMode, SESSION_MODES } from "./sessionModes";
import { createHttpSessionsApi, normalizeSummary } from "./sessionsApi";
import { MockSessionsApi } from "./sessionsMock";
import { wireMessagesToTimeline } from "./timeline";

describe("the three chat modes", () => {
  it.each([
    ["quick", "ask"], ["research", "ask"], ["maintain", "agent"], ["general", "agent"],
    ["unrecognised", "agent"], ["ask", "ask"], ["agent", "agent"], ["plan", "plan"],
  ])("presents %s as %s in the list, saved history and live stream", (stored, visible) => {
    expect(normalizeMode(stored)).toBe(visible);
    expect(normalizeSummary({ id: "old", mode: stored })?.mode).toBe(visible);
    const meta = { message_modes: { 0: stored } };
    const items = wireMessagesToTimeline([{ index: 0, role: "user", content: [{ type: "text", text: "original" }] }], meta);
    expect(items).toMatchObject([{ text: "original", mode: visible }]);
    expect(meta.message_modes[0]).toBe(stored);
    expect(applyRunEvent(initialRunState("old"), { seq: 1, type: "run_start", run_id: "r", mode: stored }).mode).toBe(visible);
  });

  it("ignores extra modes from older tools and colour catalogs", () => {
    const names = ["quick", "plan", "research", "ask", "agent", "maintain", "other"];
    hydrateModes(names.filter((name) => !(name in MODE_LABELS)).map((name) => ({
      name, ui_color: "#abc", tool_whitelist: [], allowed_permissions: null,
    })));
    expect(Object.keys(MODE_COLORS).sort()).toEqual(["agent", "ask", "plan"]);
    expect(SESSION_MODES.map((m) => MODE_LABELS[m])).toEqual(["Ask", "Agent", "Plan"]);
    const menu = buildToolsMenu({ modes: Object.fromEntries(names.map((name) => [name, []])) });
    expect(menu.map((item) => item.label)).toEqual(["Ask", "Agent", "Plan"]);
  });

  it("posts only canonical mode overrides on create, send and rerun", async () => {
    const fetch = vi.fn(async (_url: string, _init?: RequestInit) =>
      new Response(JSON.stringify({ id: "c", chat_id: "c", run_id: "r" })));
    vi.stubGlobal("fetch", fetch);
    try {
      const api = createHttpSessionsApi("");
      await api.createChat("p", { mode: "quick" });
      await api.sendMessage("c", { text: "x", mode: "research" });
      await api.rerunMessage("c", 0, { mode: "maintain" });
      expect(fetch.mock.calls.map(([, init]) => JSON.parse(String(init?.body)).mode)).toEqual(["ask", "ask", "agent"]);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("stores canonical modes for new mock chats and their turns", async () => {
    const api = new MockSessionsApi();
    const project = await api.createProject("/p");
    const chat = await api.createChat(project.id, { mode: "quick" });
    expect(chat.mode).toBe("ask");
    expect((await api.loadChat(chat.id)).meta.mode).toBe("ask");
    await api.sendMessage(chat.id, { text: "one", mode: "research" });
    api.endRun(chat.id, "completed", "answer one");
    await api.sendMessage(chat.id, { text: "two", mode: "unknown" });
    expect((await api.loadChat(chat.id)).meta).toMatchObject({ mode: "agent", message_modes: { 0: "ask", 2: "agent" } });
    api.endRun(chat.id);
  });
});
