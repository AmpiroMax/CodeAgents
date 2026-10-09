import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AppProviders } from "./components/AppProviders";
import { ChatHeader } from "./components/ChatHeader";
import { ChatTimeline } from "./components/ChatTimeline";
import { CommandPalette } from "./components/CommandPalette";
import { Composer } from "./components/Composer";
import { ConfirmDialog, PromptDialog } from "./components/ConfirmDialog";
import { ContextMenu, type MenuRequest } from "./components/ContextMenu";
import { ExitConfirm } from "./components/ExitConfirm";
import { MetricsPanel } from "./components/MetricsPanel";
import { ModeStyles } from "./components/ModeStyles";
import { EmptyState } from "./components/EmptyState";
import { buildPaletteCommands } from "./components/paletteMenus";
import { PermissionDialog } from "./components/PermissionDialog";
import { PlanBanner } from "./components/PlanBanner";
import { PlanDismissConfirm } from "./components/PlanDismissConfirm";
import { PlanViewer } from "./components/PlanViewer";
import { ProjectDialog } from "./components/ProjectDialog";
import { ResearchViewer } from "./components/ResearchViewer";
import { SIDEBAR_DEFAULT, Sidebar, clampSidebarWidth } from "./components/Sidebar";
import { StatusBar } from "./components/StatusBar";
import { useTheme } from "./design-system/ThemeProvider";
import { useBackendInfo, useBudgetPreview } from "./hooks/useBackendInfo";
import { useChatMenus, type ChatDialog } from "./hooks/useChatMenus";
import { useEmbedHost } from "./hooks/useEmbedHost";
import { usePersistentState } from "./hooks/usePersistentState";
import { usePlans } from "./hooks/usePlans";
import { useProjects } from "./hooks/useProjects";
import { useSessionStream } from "./hooks/useSessionStream";
import { useSessionsStatus } from "./hooks/useSessionsStatus";
import { useShortcuts } from "./hooks/useShortcuts";
import {
  defaultApiBase,
  listResearchReports,
  refreshIndex,
  rejectPlan,
  uploadBase64,
  type Plan,
  type ResearchReport,
} from "./lib/api";
import { hasNativeFeature, installBridge } from "./lib/bridge";
import { appendInsertedText, parseEmbedParams, resolveFilePath, type FileRef } from "./lib/embed";
import {
  isRunActive,
  mergePersistedWithRun,
  pendingToolOf,
  type ChatRunState,
} from "./lib/runState";
import { RunStore } from "./lib/runStore";
import {
  BusyError,
  SESSION_MODES,
  createHttpSessionsApi,
  normalizeMode,
  type Project,
  type RunEvent,
  type SessionMode,
  type SessionStatus,
  type SessionsApi,
  type SessionsEvent,
} from "./lib/sessionsApi";
import { createMockSessionsApi } from "./lib/sessionsMock";
import {
  NO_PROJECT,
  buildSidebarGroups,
  findChat,
  flattenVisibleChats,
  nextUnseen,
} from "./lib/sidebar";
import { buildAppShortcuts } from "./lib/shortcuts";
import { wireMessagesToTimeline, type TimelineItem } from "./lib/timeline";
import type { WireChat } from "./lib/api";

const ACTIVE_CHAT_KEY = "codeagents.activeChat";
const PLAN_TOOLS = new Set(["create_plan", "patch_plan", "mark_step"]);
const PLACEHOLDER_TITLES = new Set(["", "New chat", "Untitled chat"]);

type DialogState = ChatDialog | null;

function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result ?? "");
      const comma = result.indexOf(",");
      resolve(comma >= 0 ? result.slice(comma + 1) : result);
    };
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

function readStoredChat(): string | null {
  try {
    return window.localStorage.getItem(ACTIVE_CHAT_KEY);
  } catch {
    return null;
  }
}

function metaString(chat: WireChat | null, key: string): string {
  const v = chat?.meta?.[key];
  return typeof v === "string" ? v : "";
}

function AppInner() {
  const params = useMemo(() => parseEmbedParams(window.location.search), []);
  const embedded = params.embed !== null;
  const base = useMemo(() => defaultApiBase(), []);
  const mock = params.mock || import.meta.env.VITE_MOCK === "1";
  const api = useMemo<SessionsApi>(
    () => (mock ? createMockSessionsApi({ autoRun: true, seed: true }) : createHttpSessionsApi(base)),
    [base, mock],
  );
  const bridge = useMemo(() => installBridge(window), []);
  const canPickFolder = useMemo(() => hasNativeFeature(window, "pickFolder"), []);
  const store = useMemo(() => new RunStore(), []);
  const theme = useTheme();

  // ── selection ──────────────────────────────────────────────────────
  const [activeChatId, setActiveChatId] = useState<string | null>(
    () => params.chatId ?? (embedded ? null : readStoredChat()),
  );
  const [draftProjectId, setDraftProjectId] = useState<string | null>(params.projectId);
  const activeChatRef = useRef(activeChatId);
  activeChatRef.current = activeChatId;

  useEffect(() => {
    if (embedded) return;
    try {
      if (activeChatId) window.localStorage.setItem(ACTIVE_CHAT_KEY, activeChatId);
      else window.localStorage.removeItem(ACTIVE_CHAT_KEY);
    } catch {
      // storage unavailable — fine
    }
  }, [activeChatId, embedded]);

  // ── layout ─────────────────────────────────────────────────────────
  const [sidebarWidth, setSidebarWidth] = usePersistentState<number>(
    "codeagents.sidebarWidth",
    SIDEBAR_DEFAULT,
  );
  const [sidebarCollapsed, setSidebarCollapsed] = usePersistentState<boolean>(
    "codeagents.sidebarCollapsed",
    false,
  );
  const [collapsedGroups, setCollapsedGroups] = usePersistentState<Record<string, boolean>>(
    "codeagents.collapsedGroups",
    {},
  );
  const showSidebar = !embedded && !sidebarCollapsed;

  // ── per-chat UI state (all keyed so nothing leaks between chats) ───
  const draftKey = activeChatId ?? `new:${draftProjectId ?? ""}`;
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [modeByKey, setModeByKey] = useState<Record<string, SessionMode>>({});
  const [modelByKey, setModelByKey] = useState<Record<string, string>>({});
  const [errorByKey, setErrorByKey] = useState<Record<string, string>>({});
  const [files, setFiles] = useState<File[]>([]);
  const [defaultModel, setDefaultModel] = usePersistentState<string>("codeagents.model", "");
  const [unseen, setUnseen] = useState<ReadonlySet<string>>(() => new Set());
  const [dismissedDecision, setDismissedDecision] = useState<string | null>(null);
  const pendingTitles = useRef(new Map<string, { prompt: string; model: string }>());
  const composerRef = useRef<HTMLTextAreaElement | null>(null);

  const setErrorFor = useCallback((key: string, message: string | null) => {
    setErrorByKey((cur) => {
      if (!message) {
        if (!(key in cur)) return cur;
        const next = { ...cur };
        delete next[key];
        return next;
      }
      return { ...cur, [key]: message };
    });
  }, []);

  useEffect(() => {
    setFiles([]);
    setDismissedDecision(null);
  }, [draftKey]);

  // ── backend extras (old endpoints) ─────────────────────────────────
  const { healthOk, serverVersion, models, modesVersion, loadedOllamaModels, toolsByMode } =
    useBackendInfo(base, mock);

  // ── projects + live statuses ───────────────────────────────────────
  const projects = useProjects(api);
  const {
    data,
    applyEvent,
    refresh: refreshProjects,
    refreshGroup,
    patchChat,
    createChat,
    renameChat,
    deleteChat,
    renameProject,
    deleteProject,
  } = projects;
  const dataRef = useRef(data);
  dataRef.current = data;
  const refreshTimers = useRef(new Map<string, number>());

  const scheduleGroupRefresh = useCallback(
    (groupKey: string) => {
      const timers = refreshTimers.current;
      if (timers.has(groupKey)) return;
      timers.set(
        groupKey,
        window.setTimeout(() => {
          timers.delete(groupKey);
          void refreshGroup(groupKey);
        }, 300),
      );
    },
    [refreshGroup],
  );

  const { run, chat, chatError, connection, wake } = useSessionStream(api, store, activeChatId, {
    onEvent: (chatId: string, ev: RunEvent) => {
      if (
        chatId === activeChatRef.current &&
        (ev.type === "tool_result" || ev.type === "tool_call") &&
        PLAN_TOOLS.has(String(ev.name ?? ""))
      ) {
        void refreshPlansRef.current();
      }
    },
    onSettled: (chatId: string, chat: WireChat | null, run: ChatRunState) => {
      const endStatus: SessionStatus = run.endStatus === "error" ? "error" : "idle";
      patchChat(chatId, { status: endStatus });
      const pending = pendingTitles.current.get(chatId);
      if (pending && run.runId) {
        pendingTitles.current.delete(chatId);
        const current = metaString(chat, "title");
        if (PLACEHOLDER_TITLES.has(current.trim())) {
          void api
            .autoTitle(chatId, pending.prompt, pending.model || undefined)
            .then((title) => {
              if (title) patchChat(chatId, { title });
            })
            .catch(() => undefined);
        }
      }
      if (chatId === activeChatRef.current) {
        setBuildingPlanId(null);
        void refreshPlansRef.current();
      }
    },
    onIdle: (chatId: string) => {
      // The list may still say "running" (e.g. the status stream was down
      // when the run ended); the chat's own event stream is authoritative.
      const hit = findChat(dataRef.current, chatId);
      if (hit && (hit.chat.status === "running" || hit.chat.status === "awaiting_approval")) {
        patchChat(chatId, { status: "idle" });
      }
    },
  });

  const onSessionsEvent = useCallback(
    (ev: SessionsEvent) => {
      const result = applyEvent(ev);
      if (!result) return;
      if (result.refreshGroup) scheduleGroupRefresh(result.refreshGroup);
      if (ev.type === "session_status") {
        setUnseen((cur) =>
          nextUnseen(cur, ev.chat_id, result.previousStatus, ev.status, activeChatRef.current),
        );
        if (ev.status === "running" || ev.status === "awaiting_approval") {
          wake(ev.chat_id);
        }
      }
    },
    [applyEvent, scheduleGroupRefresh, wake],
  );
  const status = useSessionsStatus(api, {
    onEvent: onSessionsEvent,
    onReconnect: () => void refreshProjects(),
  });

  // ── derived view of the open chat ──────────────────────────────────
  const activeHit = activeChatId ? findChat(data, activeChatId) : null;
  const activeSummary = activeHit?.chat ?? null;
  const chatProjectId =
    activeSummary?.project_id ??
    (metaString(chat, "project_id") || null) ??
    null;
  const viewProjectId = activeChatId ? chatProjectId : draftProjectId;
  const viewProject: Project | null =
    data.projects.find((p) => p.id === viewProjectId) ?? null;
  // The open chat's own event stream is the source of truth; ``sending``
  // covers the gap between the POST and the run's first event.
  const [sending, setSending] = useState(false);
  const running = isRunActive(run) || sending;
  const pendingTool = pendingToolOf(run);

  const mode: SessionMode =
    modeByKey[draftKey] ??
    (activeSummary ? activeSummary.mode : null) ??
    normalizeMode(metaString(chat, "mode") || "agent");
  const model =
    modelByKey[draftKey] ?? activeSummary?.last_model ?? (metaString(chat, "last_model") || defaultModel);
  const title = activeChatId
    ? activeSummary?.title || metaString(chat, "title") || "New chat"
    : viewProject
      ? `New chat in ${viewProject.name}`
      : "New chat";
  const input = drafts[draftKey] ?? "";
  const error = errorByKey[draftKey] ?? (activeChatId && !chat ? chatError : null);

  // Clear the "finished while away" dot once the chat is opened.
  useEffect(() => {
    if (!activeChatId) return;
    setUnseen((cur) => {
      if (!cur.has(activeChatId)) return cur;
      const next = new Set(cur);
      next.delete(activeChatId);
      return next;
    });
  }, [activeChatId]);

  // Default the draft view to the first project once projects are known,
  // and drop a remembered chat that no longer exists.
  useEffect(() => {
    if (!projects.loaded || projects.error) return;
    if (activeChatId && chatError && !findChat(data, activeChatId)) {
      setActiveChatId(null);
    }
    if (!activeChatId && !draftProjectId && data.projects.length > 0) {
      setDraftProjectId(data.projects[0]!.id);
    }
  }, [activeChatId, chatError, data, draftProjectId, projects.error, projects.loaded]);

  // Persisted items only change when the chat is reloaded or the cut
  // point moves, so their objects stay stable while live events stream in
  // (memoised timeline rows then skip re-rendering their markdown).
  const merged = useMemo(() => mergePersistedWithRun(chat?.messages ?? [], run), [chat, run]);
  const persistedCount = merged.messages.length;
  const persistedItems = useMemo(
    () => wireMessagesToTimeline((chat?.messages ?? []).slice(0, persistedCount), chat?.meta),
    [chat, persistedCount],
  );
  const echoText = merged.echoUserText;
  const echoRunId = run?.runId ?? "run";
  const echoMode = run?.mode ?? undefined;
  const echoItem = useMemo<TimelineItem | null>(
    () =>
      echoText
        ? {
            id: `echo-${echoRunId}`,
            kind: "message",
            role: "user",
            text: echoText,
            attachments: [],
            mode: echoMode,
          }
        : null,
    [echoMode, echoRunId, echoText],
  );
  const liveItems = merged.liveItems;
  const timelineItems = useMemo<TimelineItem[]>(() => {
    if (!activeChatId) return [];
    return echoItem
      ? [...persistedItems, echoItem, ...liveItems]
      : [...persistedItems, ...liveItems];
  }, [activeChatId, echoItem, liveItems, persistedItems]);

  // ── plans ──────────────────────────────────────────────────────────
  const { plans, allPlans, refresh: refreshPlans } = usePlans(base, mock, activeChatId);
  const refreshPlansRef = useRef(refreshPlans);
  refreshPlansRef.current = refreshPlans;
  const [planViewer, setPlanViewer] = useState<Plan | null>(null);
  const [planDismiss, setPlanDismiss] = useState<Plan | null>(null);
  const [buildingPlanId, setBuildingPlanId] = useState<string | null>(null);

  // ── research reports (palette → viewer) ────────────────────────────
  const [reports, setReports] = useState<ResearchReport[]>([]);
  const [activeResearchId, setActiveResearchId] = useState<string | null>(null);

  // ── overlays ───────────────────────────────────────────────────────
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [metricsOpen, setMetricsOpen] = useState(false);
  const [exitOpen, setExitOpen] = useState(false);
  const [shuttingDown, setShuttingDown] = useState(false);
  const [dialog, setDialog] = useState<DialogState>(null);
  const [menu, setMenu] = useState<MenuRequest | null>(null);
  const permissionVisible = !!pendingTool && pendingTool.decision_id !== dismissedDecision;
  const modalOpen =
    paletteOpen ||
    metricsOpen ||
    exitOpen ||
    !!dialog ||
    !!menu ||
    !!planViewer ||
    !!planDismiss ||
    !!activeResearchId ||
    permissionVisible ||
    shuttingDown;

  useEffect(() => {
    if (!paletteOpen || !activeChatId || mock) return;
    let cancelled = false;
    void listResearchReports(base, activeChatId).then((r) => {
      if (!cancelled) setReports(r);
    });
    return () => {
      cancelled = true;
    };
  }, [activeChatId, base, mock, paletteOpen]);

  const budget = useBudgetPreview(base, mock, input, running);

  // ── actions ────────────────────────────────────────────────────────
  const focusComposer = useCallback(() => {
    window.requestAnimationFrame(() => composerRef.current?.focus());
  }, []);

  const openChat = useCallback(
    (chatId: string) => {
      setMenu(null);
      setActiveChatId(chatId);
      focusComposer();
    },
    [focusComposer],
  );

  const startDraft = useCallback(
    (projectId: string | null) => {
      setActiveChatId(null);
      if (projectId) {
        setDraftProjectId(projectId);
        setCollapsedGroups((cur) => (cur[projectId] ? { ...cur, [projectId]: false } : cur));
      }
      focusComposer();
    },
    [focusComposer, setCollapsedGroups],
  );

  const sendText = useCallback(
    async (text: string, opts: { mode?: SessionMode; withFiles?: boolean } = {}) => {
      const key = draftKey;
      const attach = opts.withFiles ? files : [];
      const trimmed = text.trim();
      if (!trimmed && attach.length === 0) return { ok: false, key };
      const sendMode = opts.mode ?? mode;
      const sendModel = model;
      setErrorFor(key, null);
      let chatId = activeChatId;
      try {
        const saved: string[] = [];
        for (const file of attach) {
          saved.push(mock ? file.name : await uploadBase64(base, file.name, await fileToBase64(file)));
        }
        const fullText = saved.length
          ? `${trimmed}\n\nAttached files:\n${saved.map((p) => `- ${p}`).join("\n")}`.trim()
          : trimmed;
        if (!chatId) {
          const projectId = draftProjectId;
          if (!projectId) throw new Error("Create a project first (New project in the sidebar).");
          const created = await createChat(projectId, {
            title: "New chat",
            mode: sendMode,
            ...(sendModel ? { model: sendModel } : {}),
          });
          chatId = created.id;
          pendingTitles.current.set(chatId, { prompt: trimmed || fullText, model: sendModel });
          setModeByKey((cur) => ({ ...cur, [created.id]: sendMode }));
          if (sendModel) setModelByKey((cur) => ({ ...cur, [created.id]: sendModel }));
          setActiveChatId(created.id);
        }
        await api.sendMessage(chatId, {
          text: fullText,
          mode: sendMode,
          ...(sendModel ? { model: sendModel } : {}),
        });
        patchChat(chatId, {
          status: "running",
          mode: sendMode,
          updated_at: new Date().toISOString(),
          ...(sendModel ? { last_model: sendModel } : {}),
        });
        wake(chatId);
        return { ok: true, key: chatId };
      } catch (e) {
        const message =
          e instanceof BusyError
            ? "This chat is still running — wait for it to finish or press Stop."
            : errorText(e);
        setErrorFor(chatId ?? key, message);
        return { ok: false, key: chatId ?? key };
      }
    },
    [
      activeChatId,
      api,
      base,
      createChat,
      draftKey,
      draftProjectId,
      files,
      mock,
      mode,
      model,
      patchChat,
      setErrorFor,
      wake,
    ],
  );

  const send = useCallback(async () => {
    if (running) return;
    const key = draftKey;
    const text = drafts[key] ?? "";
    if (!text.trim() && files.length === 0) return;
    // Clear optimistically; restore the text if sending failed.
    setDrafts((cur) => ({ ...cur, [key]: "" }));
    const sentFiles = files;
    setFiles([]);
    setSending(true);
    const result = await sendText(text, { withFiles: true }).finally(() => setSending(false));
    if (!result.ok) {
      // Put the text back where the user will see it (the freshly created
      // chat if the chat was created but the message was refused).
      setDrafts((cur) => (cur[result.key] ? cur : { ...cur, [result.key]: text }));
      if (result.key === key) setFiles((cur) => (cur.length ? cur : sentFiles));
    }
  }, [draftKey, drafts, files, running, sendText]);

  const cancelRun = useCallback(async () => {
    const chatId = activeChatRef.current;
    if (!chatId) return;
    try {
      await api.cancelRun(chatId);
    } catch (e) {
      setErrorFor(chatId, `Couldn't cancel: ${errorText(e)}`);
    }
  }, [api, setErrorFor]);

  const answerTool = useCallback(
    async (decisionId: string, approved: boolean) => {
      const chatId = activeChatRef.current;
      if (!chatId) return;
      // Optimistic: the card goes back to "running" and receives the
      // result (or the rejection) from the stream.
      store.resolvePending(chatId, decisionId, true);
      try {
        await api.confirmTool(decisionId, approved, false);
      } catch (e) {
        setErrorFor(chatId, `Couldn't deliver the decision: ${errorText(e)}`);
      }
    },
    [api, setErrorFor, store],
  );

  const approveTool = useCallback((id: string) => void answerTool(id, true), [answerTool]);
  const rejectTool = useCallback((id: string) => void answerTool(id, false), [answerTool]);

  const handleBuildPlan = useCallback(
    async (plan: Plan) => {
      const done = plan.steps.filter((s) => s.status === "done" || s.status === "skipped").length;
      const text =
        done === 0
          ? `Build the plan "${plan.title}" (plan_id=${plan.id}). Execute every step in order. Before each step call mark_step(plan_id, step_n, status="in_progress"); when done call status="done". Do not stop until all ${plan.steps.length} steps are done.`
          : `Continue the plan "${plan.title}" (plan_id=${plan.id}). ${done} of ${plan.steps.length} steps already completed. Resume from the first step whose status is not "done" or "skipped" and finish all remaining steps. Use mark_step on every transition.`;
      setModeByKey((cur) => ({ ...cur, [draftKey]: "agent" }));
      setBuildingPlanId(plan.id);
      const result = await sendText(text, { mode: "agent" });
      if (!result.ok) setBuildingPlanId(null);
    },
    [draftKey, sendText],
  );

  const host = useEmbedHost(params, {
    onInsertText: (text) => {
      setDrafts((cur) => ({ ...cur, [draftKey]: appendInsertedText(cur[draftKey] ?? "", text) }));
      focusComposer();
    },
    onThemeKind: (kind) => theme.setPreviewTheme(kind),
  });

  const setPreviewTheme = theme.setPreviewTheme;
  useEffect(() => {
    if (embedded && params.theme) setPreviewTheme(params.theme);
  }, [embedded, params.theme, setPreviewTheme]);

  const onOpenFile = useCallback(
    (ref: FileRef) => {
      const baseDir = metaString(chat, "cwd") || metaString(chat, "workspace") || viewProject?.root || "";
      host.post({
        type: "openFile",
        path: resolveFilePath(ref.path, baseDir),
        ...(ref.line ? { line: ref.line } : {}),
      });
    },
    [chat, host, viewProject?.root],
  );

  // ── dialogs for sidebar actions ────────────────────────────────────
  const onChatDeleted = useCallback(
    (chatId: string, projectId: string | null) => {
      store.forget(chatId);
      if (activeChatRef.current === chatId) startDraft(projectId);
    },
    [startDraft, store],
  );
  const onProjectDeleted = useCallback((projectId: string) => {
    setDraftProjectId((cur) => (cur === projectId ? null : cur));
  }, []);
  const { renameChatDialog, deleteChatDialog, chatMenuItems, projectMenuItems } = useChatMenus({
    openDialog: setDialog,
    openChat,
    startDraft,
    renameChat,
    deleteChat,
    renameProject,
    deleteProject,
    onChatDeleted,
    onProjectDeleted,
  });

  const createProjectFn = projects.createProject;
  const handleCreateProject = useCallback(
    async (root: string, name?: string) => {
      const project = await createProjectFn(root, name);
      startDraft(project.id);
    },
    [createProjectFn, startDraft],
  );

  // ── sidebar model ──────────────────────────────────────────────────
  const liveStatus: SessionStatus | null = isRunActive(run)
    ? pendingTool
      ? "awaiting_approval"
      : "running"
    : null;
  const statusOverrides = useMemo<Record<string, SessionStatus>>(
    () => (activeChatId && liveStatus ? { [activeChatId]: liveStatus } : {}),
    [activeChatId, liveStatus],
  );

  const groups = useMemo(
    () =>
      buildSidebarGroups(data, {
        activeChatId,
        unseen,
        collapsed: collapsedGroups,
        statusOverrides,
      }),
    [activeChatId, collapsedGroups, data, statusOverrides, unseen],
  );

  const runningCount = useMemo(
    () => groups.reduce((n, g) => n + g.running + g.awaiting, 0),
    [groups],
  );

  const stepChat = useCallback(
    (dir: 1 | -1) => {
      const list = flattenVisibleChats(groups);
      if (list.length === 0) return;
      const idx = list.findIndex((c) => c.id === activeChatId);
      const next = list[(idx + dir + list.length) % list.length];
      if (next) openChat(next.id);
    },
    [activeChatId, groups, openChat],
  );

  const cycleMode = useCallback(() => {
    setModeByKey((cur) => {
      const current = cur[draftKey] ?? mode;
      const idx = SESSION_MODES.indexOf(current);
      return { ...cur, [draftKey]: SESSION_MODES[(idx + 1) % SESSION_MODES.length]! };
    });
  }, [draftKey, mode]);

  const handleExit = useCallback(() => {
    setExitOpen(false);
    setShuttingDown(true);
    if (!bridge.quit()) window.close();
    window.setTimeout(() => setShuttingDown(false), 6000);
  }, [bridge]);

  // ── keyboard: one global handler, silent while a modal is open ─────
  const shortcuts = useMemo(
    () =>
      buildAppShortcuts({
        paletteOpen,
        modalOpen,
        embedded,
        running,
        isComposerFocused: () =>
          document.activeElement === composerRef.current ||
          document.activeElement === document.body ||
          document.activeElement === null,
        togglePalette: () => setPaletteOpen((v) => !v),
        newChat: () => startDraft(viewProjectId),
        toggleSidebar: () => setSidebarCollapsed((v) => !v),
        stepChat,
        cycleMode,
        cancelRun: () => void cancelRun(),
        askExit: () => setExitOpen(true),
      }),
    [
      cancelRun,
      cycleMode,
      embedded,
      modalOpen,
      paletteOpen,
      running,
      setSidebarCollapsed,
      startDraft,
      stepChat,
      viewProjectId,
    ],
  );
  useShortcuts(shortcuts, modalOpen);

  // ── command palette ────────────────────────────────────────────────
  const paletteCommands = useMemo(
    () =>
      buildPaletteCommands({
        groups,
        activeChatId,
        activeTitle: title,
        projectName: viewProject?.name ?? null,
        mode,
        model,
        models,
        themeSetting: theme.themeSetting,
        allPlans,
        toolsByMode,
        reports,
        embedded,
        sidebarCollapsed,
        actions: {
          newChat: () => startDraft(viewProjectId),
          newProject: () => setDialog({ kind: "project" }),
          openChat,
          setMode: (m) => setModeByKey((cur) => ({ ...cur, [draftKey]: m })),
          setModel: (m) => {
            setModelByKey((cur) => ({ ...cur, [draftKey]: m }));
            if (m) setDefaultModel(m);
          },
          setTheme: (t) => theme.setThemeSetting(t),
          refreshPlans: () => void refreshPlans(),
          viewPlan: setPlanViewer,
          openMetrics: () => setMetricsOpen(true),
          reindex: () => void refreshIndex(base),
          toggleSidebar: () => setSidebarCollapsed((v) => !v),
          openReport: setActiveResearchId,
          renameActiveChat: () => {
            if (activeChatId) renameChatDialog(activeChatId, title);
          },
          deleteActiveChat: () => {
            if (activeChatId) deleteChatDialog(activeChatId, title, chatProjectId);
          },
        },
      }),
    [
      activeChatId,
      allPlans,
      base,
      chatProjectId,
      deleteChatDialog,
      draftKey,
      embedded,
      groups,
      mode,
      model,
      models,
      openChat,
      refreshPlans,
      renameChatDialog,
      reports,
      setDefaultModel,
      setSidebarCollapsed,
      sidebarCollapsed,
      startDraft,
      theme,
      title,
      toolsByMode,
      viewProject,
      viewProjectId,
    ],
  );

  // ── render ─────────────────────────────────────────────────────────
  const emptyState = (
    <EmptyState
      chatLoaded={!!chat}
      hasChat={!!activeChatId}
      noProjects={projects.loaded && data.projects.length === 0}
      onNewProject={embedded ? null : () => setDialog({ kind: "project" })}
      project={viewProject}
    />
  );

  return (
    <div className={`app-shell${embedded ? " embedded" : ""}`} data-mode={mode}>
      <ModeStyles version={modesVersion} />
      {showSidebar ? (
        <Sidebar
          chatMenuItems={chatMenuItems}
          connected={status.connected}
          draftProjectId={activeChatId ? null : draftProjectId}
          error={projects.error}
          groups={groups}
          healthOk={healthOk}
          loaded={projects.loaded}
          onCollapse={() => setSidebarCollapsed(true)}
          onNewChat={startDraft}
          onNewProject={() => setDialog({ kind: "project" })}
          onOpenMenu={setMenu}
          onOpenPalette={() => setPaletteOpen(true)}
          onResize={(w) => setSidebarWidth(clampSidebarWidth(w))}
          onSelectChat={(c) => openChat(c.id)}
          onToggleGroup={(key) =>
            setCollapsedGroups((cur) => ({
              ...cur,
              [key]: !(cur[key] ?? key === NO_PROJECT),
            }))
          }
          projectMenuItems={projectMenuItems}
          serverVersion={serverVersion}
          width={clampSidebarWidth(sidebarWidth)}
        />
      ) : null}
      <main className="main-pane">
        <ChatHeader
          awaiting={!!pendingTool}
          connection={connection}
          mode={mode}
          model={model}
          models={models}
          onModeChange={(m) => setModeByKey((cur) => ({ ...cur, [draftKey]: m }))}
          onModelChange={(m) => {
            setModelByKey((cur) => ({ ...cur, [draftKey]: m }));
            setDefaultModel(m);
          }}
          onNewChat={embedded && viewProjectId ? () => startDraft(viewProjectId) : null}
          onRename={activeChatId ? () => renameChatDialog(activeChatId, title) : null}
          onStop={() => void cancelRun()}
          onToggleSidebar={() => setSidebarCollapsed(false)}
          projectName={viewProject?.name ?? null}
          cwd={metaString(chat, "cwd") || null}
          projectPath={viewProject?.root || metaString(chat, "workspace") || null}
          running={running}
          showSidebarToggle={!embedded && sidebarCollapsed}
          title={title}
        />
        <div className="chat-body">
          <PlanBanner
            building={buildingPlanId}
            onBuild={(plan) => void handleBuildPlan(plan)}
            onDismiss={(plan) => setPlanDismiss(plan)}
            onView={(plan) => setPlanViewer(plan)}
            plans={plans}
          />
          <ChatTimeline
            emptyState={emptyState}
            items={timelineItems}
            key={activeChatId ?? `draft-${draftProjectId ?? ""}`}
            onApproveTool={approveTool}
            onOpenFile={embedded ? onOpenFile : undefined}
            onRejectTool={rejectTool}
          />
        </div>
        <Composer
          canSend={!running && (input.trim().length > 0 || files.length > 0)}
          compact={embedded}
          disabled={!activeChatId && !draftProjectId}
          error={error}
          files={files}
          input={input}
          inputRef={composerRef}
          mode={mode}
          onDismissError={() => setErrorFor(draftKey, null)}
          onFilesChange={setFiles}
          onInputChange={(value) => setDrafts((cur) => ({ ...cur, [draftKey]: value }))}
          onSend={() => void send()}
          onStop={() => void cancelRun()}
          running={running}
        />
        <StatusBar
          budget={budget}
          healthOk={healthOk}
          model={model || undefined}
          modelLoading={
            !!model &&
            loadedOllamaModels.length > 0 &&
            !loadedOllamaModels.some((m) => m === model || m.startsWith(`${model}:`))
          }
          serverVersion={serverVersion}
          streaming={running}
          streamingMode={run?.mode ?? mode}
          usage={run?.usage ?? null}
        />
      </main>

      {permissionVisible && pendingTool ? (
        <PermissionDialog
          chatTitle={title}
          onApprove={() => answerTool(pendingTool.decision_id, true)}
          onLater={() => setDismissedDecision(pendingTool.decision_id)}
          onReject={() => answerTool(pendingTool.decision_id, false)}
          pending={pendingTool}
        />
      ) : null}
      <CommandPalette
        commands={paletteCommands}
        onClose={() => setPaletteOpen(false)}
        open={paletteOpen}
      />
      {metricsOpen ? <MetricsPanel base={base} onClose={() => setMetricsOpen(false)} /> : null}
      <ExitConfirm
        onCancel={() => setExitOpen(false)}
        onExit={handleExit}
        open={exitOpen}
        runningCount={runningCount}
      />
      <PlanViewer base={base} onClose={() => setPlanViewer(null)} plan={planViewer} />
      <PlanDismissConfirm
        onCancel={() => setPlanDismiss(null)}
        onConfirm={(plan) => {
          setPlanDismiss(null);
          void rejectPlan(base, plan.id)
            .then(() => refreshPlans())
            .catch((e: unknown) => setErrorFor(draftKey, errorText(e)));
        }}
        plan={planDismiss}
      />
      {activeResearchId && activeChatId ? (
        <ResearchViewer
          base={base}
          chatId={activeChatId}
          onClose={() => setActiveResearchId(null)}
          onSubmitClarify={(payload) => {
            const text =
              "skipped" in payload
                ? `submit_clarify_answers: skipped report_id=${payload.reportId}`
                : `Here are my clarifying answers for report ${payload.reportId}:\n${payload.answers
                    .map((a) => `- Q: ${a.question}\n  A: ${a.answer}`)
                    .join("\n")}`;
            setActiveResearchId(null);
            void sendText(text);
          }}
          reportId={activeResearchId}
        />
      ) : null}
      {dialog?.kind === "confirm" ? (
        <ConfirmDialog onClose={() => setDialog(null)} request={dialog.request} />
      ) : null}
      {dialog?.kind === "prompt" ? (
        <PromptDialog onClose={() => setDialog(null)} request={dialog.request} />
      ) : null}
      {dialog?.kind === "project" ? (
        <ProjectDialog
          onClose={() => setDialog(null)}
          onCreate={handleCreateProject}
          pickFolder={canPickFolder ? bridge.pickFolder : null}
        />
      ) : null}
      {menu ? <ContextMenu onClose={() => setMenu(null)} request={menu} /> : null}
      {shuttingDown ? (
        <div className="shutdown-overlay" role="alert" aria-live="assertive">
          <div className="shutdown-card">
            <div className="status-progress" aria-hidden>
              <span className="dot dot-1" />
              <span className="dot dot-2" />
              <span className="dot dot-3" />
              <span className="dot dot-4" />
              <span className="dot dot-5" />
            </div>
            <div className="shutdown-label">Shutting down…</div>
          </div>
        </div>
      ) : null}
    </div>
  );
}

export default function App() {
  return (
    <AppProviders>
      <AppInner />
    </AppProviders>
  );
}
