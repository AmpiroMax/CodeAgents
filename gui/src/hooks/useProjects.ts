import { useCallback, useEffect, useRef, useState } from "react";
import type { CreateChatOptions, Project, SessionSummary, SessionsApi, SessionsEvent } from "../lib/sessionsApi";
import {
  EMPTY_PROJECTS,
  NO_PROJECT,
  applySessionsEvent,
  findChat,
  removeChat,
  type ApplyResult,
  type ProjectsData,
} from "../lib/sidebar";

export type UseProjects = {
  data: ProjectsData;
  loaded: boolean;
  error: string | null;
  refresh: () => Promise<void>;
  /** Re-list one group; resolves to its fresh list (null if that failed). */
  refreshGroup: (groupKey: string) => Promise<SessionSummary[] | null>;
  /** Fold a ``/sessions/stream`` event in; returns what changed. */
  applyEvent: (ev: SessionsEvent) => ApplyResult | null;
  createProject: (root: string | null, name?: string, purpose?: "standalone-chat") => Promise<Project>;
  renameProject: (id: string, name: string) => Promise<void>;
  deleteProject: (id: string) => Promise<void>;
  createChat: (
    projectId: string,
    opts?: CreateChatOptions,
  ) => Promise<SessionSummary>;
  renameChat: (chatId: string, title: string) => Promise<void>;
  deleteChat: (chatId: string) => Promise<void>;
  /** Forget a chat locally (the server said it no longer exists). */
  dropChat: (chatId: string) => void;
  /** Local patch (e.g. a title we just generated). */
  patchChat: (chatId: string, patch: Partial<SessionSummary>) => void;
};

export async function loadAll(api: Pick<SessionsApi, "listProjects" | "listChats">): Promise<ProjectsData> {
  const [projects, summaries] = await Promise.all([api.listProjects(), api.listChats().catch(() => null)]);
  const chats: Record<string, SessionSummary[]> = Object.fromEntries(projects.map(p => [p.id, []]));
  chats[NO_PROJECT] = [];
  if (!summaries) {
    await Promise.all(Object.keys(chats).map(async key => {
      chats[key] = await api.listChats(key === NO_PROJECT ? null : key).catch(() => []);
    }));
    return { projects, chats };
  }
  for (const summary of summaries) {
    const key = summary.project_id ?? NO_PROJECT;
    if (Object.hasOwn(chats, key)) chats[key].push(summary);
  }
  return { projects, chats };
}

export function useProjects(api: SessionsApi): UseProjects {
  const [data, setData] = useState<ProjectsData>(EMPTY_PROJECTS);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Synchronous mirror so ``applyEvent`` can report what changed.
  const dataRef = useRef<ProjectsData>(EMPTY_PROJECTS);
  const refreshSeq = useRef(0);

  const commit = useCallback((next: ProjectsData) => {
    dataRef.current = next;
    setData(next);
  }, []);

  const refresh = useCallback(async () => {
    const seq = ++refreshSeq.current;
    try {
      const next = await loadAll(api);
      if (seq !== refreshSeq.current) return; // a newer refresh won
      commit(next);
      setError(null);
    } catch (e) {
      if (seq === refreshSeq.current) setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (seq === refreshSeq.current) setLoaded(true);
    }
  }, [api, commit]);

  const refreshGroup = useCallback(
    async (groupKey: string) => {
      if (groupKey !== NO_PROJECT && !dataRef.current.projects.some((p) => p.id === groupKey)) {
        await refresh();
        return dataRef.current.chats[groupKey] ?? null;
      }
      try {
        const list = await api.listChats(groupKey === NO_PROJECT ? null : groupKey);
        const cur = dataRef.current;
        commit({ ...cur, chats: { ...cur.chats, [groupKey]: list } });
        return list;
      } catch {
        // keep the stale list; the next refresh will fix it
        return null;
      }
    },
    [api, commit, refresh],
  );

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const applyEvent = useCallback(
    (ev: SessionsEvent) => {
      const result = applySessionsEvent(dataRef.current, ev);
      if (result.data !== dataRef.current) commit(result.data);
      return result;
    },
    [commit],
  );

  const patchChat = useCallback(
    (chatId: string, patch: Partial<SessionSummary>) => {
      const cur = dataRef.current;
      const hit = findChat(cur, chatId);
      if (!hit) return;
      commit({
        ...cur,
        chats: {
          ...cur.chats,
          [hit.groupKey]: (cur.chats[hit.groupKey] ?? []).map((c) =>
            c.id === chatId ? { ...c, ...patch } : c,
          ),
        },
      });
    },
    [commit],
  );

  const createProject = useCallback(
    async (root: string | null, name?: string, purpose?: "standalone-chat") => {
      const project = await api.createProject(root, name, purpose);
      await refresh();
      return project;
    },
    [api, refresh],
  );

  const renameProject = useCallback(
    async (id: string, name: string) => {
      const updated = await api.renameProject(id, name);
      const cur = dataRef.current;
      commit({ ...cur, projects: cur.projects.map((p) => (p.id === id ? updated : p)) });
    },
    [api, commit],
  );

  const deleteProject = useCallback(
    async (id: string) => {
      await api.deleteProject(id);
      await refresh();
    },
    [api, refresh],
  );

  const createChat = useCallback(
    async (projectId: string, opts?: CreateChatOptions) => {
      const chat = await api.createChat(projectId, opts);
      const cur = dataRef.current;
      const list = cur.chats[projectId] ?? [];
      commit({
        ...cur,
        chats: { ...cur.chats, [projectId]: [chat, ...list.filter((c) => c.id !== chat.id)] },
      });
      return chat;
    },
    [api, commit],
  );

  const renameChat = useCallback(
    async (chatId: string, title: string) => {
      await api.renameChat(chatId, title);
      patchChat(chatId, { title });
    },
    [api, patchChat],
  );

  const dropChat = useCallback(
    (chatId: string) => {
      const cur = dataRef.current;
      const next = removeChat(cur, chatId);
      if (next !== cur) commit(next);
    },
    [commit],
  );

  const deleteChat = useCallback(
    async (chatId: string) => {
      await api.deleteChat(chatId);
      dropChat(chatId);
    },
    [api, dropChat],
  );

  return {
    data,
    loaded,
    error,
    refresh,
    refreshGroup,
    applyEvent,
    createProject,
    renameProject,
    deleteProject,
    createChat,
    renameChat,
    deleteChat,
    dropChat,
    patchChat,
  };
}
