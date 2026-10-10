/**
 * Pure model behind the projects sidebar: holding the project/chat lists,
 * folding ``/sessions/stream`` events into them, and grouping chats under
 * their projects with live status indicators.
 */
import type { Project, SessionStatus, SessionSummary, SessionsEvent } from "./sessionsApi";

/** Key of the pseudo-group holding chats without a project. */
export const NO_PROJECT = "__none__";

export type ProjectsData = {
  projects: Project[];
  /** project id (or ``NO_PROJECT``) → chats of that project. */
  chats: Record<string, SessionSummary[]>;
};

export const EMPTY_PROJECTS: ProjectsData = { projects: [], chats: {} };

export type SidebarChat = SessionSummary & {
  /** Finished (or failed) while the user was looking at another chat. */
  unseen: boolean;
  active: boolean;
};

export type SidebarGroup = {
  key: string;
  project: Project | null;
  name: string;
  root: string;
  chats: SidebarChat[];
  running: number;
  awaiting: number;
  collapsed: boolean;
};

export function sortChats(chats: SessionSummary[]): SessionSummary[] {
  return [...chats].sort((a, b) => {
    const byTime = (b.updated_at || "").localeCompare(a.updated_at || "");
    return byTime !== 0 ? byTime : a.id.localeCompare(b.id);
  });
}

export function findChat(
  data: ProjectsData,
  chatId: string,
): { chat: SessionSummary; groupKey: string } | null {
  for (const [groupKey, list] of Object.entries(data.chats)) {
    const chat = list.find((c) => c.id === chatId);
    if (chat) return { chat, groupKey };
  }
  return null;
}

function patchChat(
  data: ProjectsData,
  chatId: string,
  patch: (chat: SessionSummary) => SessionSummary,
): ProjectsData | null {
  const hit = findChat(data, chatId);
  if (!hit) return null;
  const list = data.chats[hit.groupKey] ?? [];
  return {
    ...data,
    chats: {
      ...data.chats,
      [hit.groupKey]: list.map((c) => (c.id === chatId ? patch(c) : c)),
    },
  };
}

/** The lists without ``chatId`` — the same object when it isn't listed. */
export function removeChat(data: ProjectsData, chatId: string): ProjectsData {
  if (!findChat(data, chatId)) return data;
  const chats: Record<string, SessionSummary[]> = {};
  for (const [key, list] of Object.entries(data.chats)) {
    chats[key] = list.some((c) => c.id === chatId) ? list.filter((c) => c.id !== chatId) : list;
  }
  return { ...data, chats };
}

export type ApplyResult = {
  data: ProjectsData;
  /** The event referenced a chat we don't have: refresh this group. */
  refreshGroup: string | null;
  /** Previous status of the chat, when it changed. */
  previousStatus: SessionStatus | null;
};

/** Fold one ``/sessions/stream`` event into the lists. */
export function applySessionsEvent(data: ProjectsData, ev: SessionsEvent): ApplyResult {
  if (ev.type === "ping") return { data, refreshGroup: null, previousStatus: null };
  const hit = findChat(data, ev.chat_id);
  const groupOf = (projectId: string | null) => projectId ?? NO_PROJECT;
  if (!hit) {
    const projectId = ev.type === "inbox" ? null : ev.project_id;
    return { data, refreshGroup: groupOf(projectId), previousStatus: null };
  }
  switch (ev.type) {
    case "session_status": {
      const previous = hit.chat.status;
      if (previous === ev.status) return { data, refreshGroup: null, previousStatus: null };
      const next = patchChat(data, ev.chat_id, (c) => ({
        ...c,
        status: ev.status,
        // Inbox messages are delivered at the start of the next run.
        inbox_unread:
          ev.status === "running" && previous !== "awaiting_approval" ? 0 : c.inbox_unread,
      }));
      return { data: next ?? data, refreshGroup: null, previousStatus: previous };
    }
    case "inbox": {
      const next = patchChat(data, ev.chat_id, (c) => ({ ...c, inbox_unread: c.inbox_unread + 1 }));
      return { data: next ?? data, refreshGroup: null, previousStatus: null };
    }
    case "chat_updated": {
      const moved = groupOf(ev.project_id) !== hit.groupKey;
      const next = patchChat(data, ev.chat_id, (c) => ({ ...c, title: ev.title || c.title }));
      return {
        data: next ?? data,
        refreshGroup: moved ? groupOf(ev.project_id) : null,
        previousStatus: null,
      };
    }
  }
}

/** Track chats that finished while not in view (a Codex-style dot). */
export function nextUnseen(
  unseen: ReadonlySet<string>,
  chatId: string,
  previous: SessionStatus | null,
  status: SessionStatus,
  activeChatId: string | null,
): ReadonlySet<string> {
  const wasBusy = previous === "running" || previous === "awaiting_approval";
  const nowDone = status === "idle" || status === "error";
  if (wasBusy && nowDone && chatId !== activeChatId && !unseen.has(chatId)) {
    const next = new Set(unseen);
    next.add(chatId);
    return next;
  }
  if ((status === "running" || chatId === activeChatId) && unseen.has(chatId)) {
    const next = new Set(unseen);
    next.delete(chatId);
    return next;
  }
  return unseen;
}

export function buildSidebarGroups(
  data: ProjectsData,
  opts: {
    activeChatId?: string | null;
    unseen?: ReadonlySet<string>;
    collapsed?: Readonly<Record<string, boolean>>;
    /** Locally known statuses that beat the list (e.g. the open chat). */
    statusOverrides?: Readonly<Record<string, SessionStatus>>;
  } = {},
): SidebarGroup[] {
  const activeChatId = opts.activeChatId ?? null;
  const unseen = opts.unseen ?? new Set<string>();
  const collapsed = opts.collapsed ?? {};
  const overrides = opts.statusOverrides ?? {};

  const toSidebar = (list: SessionSummary[]): SidebarChat[] =>
    sortChats(list).map((c) => ({
      ...c,
      status: overrides[c.id] ?? c.status,
      unseen: unseen.has(c.id) && c.id !== activeChatId,
      active: c.id === activeChatId,
    }));

  const count = (chats: SidebarChat[], s: SessionStatus) =>
    chats.filter((c) => c.status === s).length;

  const groups: SidebarGroup[] = data.projects.map((project) => {
    const chats = toSidebar(data.chats[project.id] ?? []);
    return {
      key: project.id,
      project,
      name: project.name,
      root: project.root,
      chats,
      running: count(chats, "running"),
      awaiting: count(chats, "awaiting_approval"),
      collapsed: collapsed[project.id] ?? false,
    };
  });

  const orphans = toSidebar(data.chats[NO_PROJECT] ?? []);
  if (orphans.length > 0) {
    groups.push({
      key: NO_PROJECT,
      project: null,
      name: "Other chats",
      root: "",
      chats: orphans,
      running: count(orphans, "running"),
      awaiting: count(orphans, "awaiting_approval"),
      // Legacy/unassigned chats start folded so projects stay in focus.
      collapsed: collapsed[NO_PROJECT] ?? true,
    });
  }
  return groups;
}

/** Chats in visual order (for ⌘⇧[ / ⌘⇧] navigation). */
export function flattenVisibleChats(groups: SidebarGroup[]): SidebarChat[] {
  return groups.flatMap((g) => (g.collapsed ? g.chats.filter((c) => c.active) : g.chats));
}

/** Relative "3m" / "2h" / "4d" label for the sidebar. */
export function relativeTime(iso: string, now: number = Date.now()): string {
  const t = Date.parse(iso);
  if (!Number.isFinite(t)) return "";
  const s = Math.max(0, Math.round((now - t) / 1000));
  if (s < 60) return "now";
  const m = Math.round(s / 60);
  if (m < 60) return `${m}m`;
  const h = Math.round(m / 60);
  if (h < 24) return `${h}h`;
  const d = Math.round(h / 24);
  if (d < 30) return `${d}d`;
  const mo = Math.round(d / 30);
  return mo < 12 ? `${mo}mo` : `${Math.round(mo / 12)}y`;
}
