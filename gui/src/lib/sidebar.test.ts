import { describe, expect, it, vi } from "vitest";
import { loadAll } from "../hooks/useProjects";
import type { Project, SessionSummary } from "./sessionsApi";
import {
  NO_PROJECT,
  applySessionsEvent,
  buildSidebarGroups,
  findChat,
  flattenVisibleChats,
  nextUnseen,
  relativeTime,
  removeChat,
  type ProjectsData,
} from "./sidebar";

const project = (id: string, name: string): Project => ({
  id,
  name,
  root: `/work/${name}`,
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:00:00Z",
});

const chat = (id: string, projectId: string | null, updated: string, extra: Partial<SessionSummary> = {}): SessionSummary => ({
  id,
  project_id: projectId,
  title: id.toUpperCase(),
  updated_at: updated,
  status: "idle",
  mode: "agent",
  last_model: null,
  inbox_unread: 0,
  ...extra,
});

function sample(): ProjectsData {
  return {
    projects: [project("p1", "games"), project("p2", "papers")],
    chats: {
      p1: [
        chat("a", "p1", "2026-01-01T10:00:00Z"),
        chat("b", "p1", "2026-01-03T10:00:00Z", { status: "running" }),
        chat("c", "p1", "2026-01-02T10:00:00Z", { status: "awaiting_approval" }),
      ],
      p2: [],
      [NO_PROJECT]: [chat("x", null, "2026-01-01T00:00:00Z")],
    },
  };
}

describe("loading the sidebar", () => {
  it("loads all groups with two calls and keeps the server order", async () => {
    const { projects, chats } = sample();
    const listProjects = vi.fn(async () => projects);
    const listChats = vi.fn(async () => [
      ...chats.p1, ...chats[NO_PROJECT], chat("deleted", "missing", ""),
    ]);
    expect(await loadAll({ listProjects, listChats })).toEqual({ projects, chats });
    expect(listProjects.mock.calls).toEqual([[]]);
    expect(listChats.mock.calls).toEqual([[]]);
  });

  it("keeps available groups if the aggregate and one project request fail", async () => {
    const { projects, chats } = sample();
    const listChats = vi.fn(async (id?: string | null) => {
      if (id === undefined || id === "p2") throw new Error("unavailable");
      return chats[id ?? NO_PROJECT];
    });
    expect(await loadAll({ listProjects: async () => projects, listChats })).toEqual({ projects, chats });
    expect(listChats).toHaveBeenCalledTimes(4);
  });
});

describe("buildSidebarGroups", () => {
  it("groups chats under their projects, newest first", () => {
    const groups = buildSidebarGroups(sample());
    expect(groups.map((g) => g.key)).toEqual(["p1", "p2", NO_PROJECT]);
    expect(groups[0]!.chats.map((c) => c.id)).toEqual(["b", "c", "a"]);
    expect(groups[0]!.running).toBe(1);
    expect(groups[0]!.awaiting).toBe(1);
    expect(groups[1]!.chats).toEqual([]);
  });

  it("puts project-less chats in a folded 'Other chats' group", () => {
    const groups = buildSidebarGroups(sample());
    const other = groups.at(-1)!;
    expect(other.project).toBeNull();
    expect(other.name).toBe("Other chats");
    expect(other.collapsed).toBe(true);
    expect(buildSidebarGroups(sample(), { collapsed: { [NO_PROJECT]: false } }).at(-1)!.collapsed).toBe(false);
  });

  it("omits the 'Other chats' group when empty", () => {
    const data = sample();
    data.chats[NO_PROJECT] = [];
    expect(buildSidebarGroups(data).map((g) => g.key)).toEqual(["p1", "p2"]);
  });

  it("marks the active chat, unseen chats and applies status overrides", () => {
    const groups = buildSidebarGroups(sample(), {
      activeChatId: "a",
      unseen: new Set(["a", "c"]),
      statusOverrides: { a: "running" },
      collapsed: { p2: true },
    });
    const byId = Object.fromEntries(groups[0]!.chats.map((c) => [c.id, c]));
    expect(byId.a).toMatchObject({ active: true, unseen: false, status: "running" });
    expect(byId.c).toMatchObject({ active: false, unseen: true });
    expect(groups[0]!.running).toBe(2);
    expect(groups[1]!.collapsed).toBe(true);
  });

  it("flattens visible chats for keyboard navigation", () => {
    const groups = buildSidebarGroups(sample(), { activeChatId: "x", collapsed: { p1: true } });
    // p1 folded (none active there), p2 empty, Other folded but holds the active chat.
    expect(flattenVisibleChats(groups).map((c) => c.id)).toEqual(["x"]);
    const open = buildSidebarGroups(sample());
    expect(flattenVisibleChats(open).map((c) => c.id)).toEqual(["b", "c", "a"]);
  });
});

describe("applySessionsEvent", () => {
  it("updates status and reports the previous one", () => {
    const res = applySessionsEvent(sample(), {
      type: "session_status",
      chat_id: "b",
      project_id: "p1",
      status: "idle",
    });
    expect(res.previousStatus).toBe("running");
    expect(res.data.chats.p1!.find((c) => c.id === "b")!.status).toBe("idle");
    expect(res.refreshGroup).toBeNull();
  });

  it("is a no-op for an unchanged status", () => {
    const data = sample();
    const res = applySessionsEvent(data, {
      type: "session_status",
      chat_id: "b",
      project_id: "p1",
      status: "running",
    });
    expect(res.data).toBe(data);
    expect(res.previousStatus).toBeNull();
  });

  it("counts inbox messages and clears them when a new run starts", () => {
    let data = applySessionsEvent(sample(), {
      type: "inbox",
      chat_id: "a",
      from_chat_id: "b",
      preview: "hi",
    }).data;
    data = applySessionsEvent(data, { type: "inbox", chat_id: "a", from_chat_id: "b", preview: "again" }).data;
    expect(data.chats.p1!.find((c) => c.id === "a")!.inbox_unread).toBe(2);
    data = applySessionsEvent(data, {
      type: "session_status",
      chat_id: "a",
      project_id: "p1",
      status: "running",
    }).data;
    expect(data.chats.p1!.find((c) => c.id === "a")!.inbox_unread).toBe(0);
  });

  it("keeps the inbox count when resuming after an approval", () => {
    const data = sample();
    data.chats.p1 = data.chats.p1!.map((c) => (c.id === "c" ? { ...c, inbox_unread: 1 } : c));
    const res = applySessionsEvent(data, {
      type: "session_status",
      chat_id: "c",
      project_id: "p1",
      status: "running",
    });
    expect(res.data.chats.p1!.find((c) => c.id === "c")!.inbox_unread).toBe(1);
  });

  it("renames chats and asks for a refresh of unknown or moved chats", () => {
    const renamed = applySessionsEvent(sample(), {
      type: "chat_updated",
      chat_id: "a",
      project_id: "p1",
      title: "Snake",
    });
    expect(renamed.data.chats.p1!.find((c) => c.id === "a")!.title).toBe("Snake");
    expect(renamed.refreshGroup).toBeNull();

    const unknown = applySessionsEvent(sample(), {
      type: "session_status",
      chat_id: "new",
      project_id: "p2",
      status: "running",
    });
    expect(unknown.refreshGroup).toBe("p2");

    const moved = applySessionsEvent(sample(), {
      type: "chat_updated",
      chat_id: "x",
      project_id: "p2",
      title: "X",
    });
    expect(moved.refreshGroup).toBe("p2");
  });

  it("ignores pings", () => {
    const data = sample();
    expect(applySessionsEvent(data, { type: "ping" }).data).toBe(data);
  });
});

describe("removeChat", () => {
  it("drops a chat that 404'd (deleted in another window) and keeps the rest", () => {
    const data = sample();
    const next = removeChat(data, "c");
    expect(next.chats.p1!.map((c) => c.id)).toEqual(["a", "b"]);
    expect(next.chats[NO_PROJECT]).toBe(data.chats[NO_PROJECT]);
    expect(findChat(next, "c")).toBeNull();
    expect(buildSidebarGroups(next)[0]!.awaiting).toBe(0);
  });

  it("is a no-op for chats it doesn't list", () => {
    const data = sample();
    expect(removeChat(data, "nope")).toBe(data);
  });
});

describe("nextUnseen", () => {
  it("flags chats that finish in the background and clears them on open/new run", () => {
    let unseen: ReadonlySet<string> = new Set();
    unseen = nextUnseen(unseen, "b", "running", "idle", "a");
    expect([...unseen]).toEqual(["b"]);
    // Finishing the chat you're looking at doesn't flag it.
    expect(nextUnseen(new Set(), "a", "running", "idle", "a").size).toBe(0);
    // A new run clears the flag.
    expect(nextUnseen(unseen, "b", "idle", "running", "a").size).toBe(0);
    // Unrelated transitions keep the same set object.
    expect(nextUnseen(unseen, "c", null, "idle", "a")).toBe(unseen);
  });
});

describe("relativeTime", () => {
  const now = Date.parse("2026-01-10T12:00:00Z");
  it("formats compact ages", () => {
    expect(relativeTime("2026-01-10T11:59:30Z", now)).toBe("now");
    expect(relativeTime("2026-01-10T11:55:00Z", now)).toBe("5m");
    expect(relativeTime("2026-01-10T09:00:00Z", now)).toBe("3h");
    expect(relativeTime("2026-01-08T12:00:00Z", now)).toBe("2d");
    expect(relativeTime("not a date", now)).toBe("");
  });
});
