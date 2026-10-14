import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AppProviders } from "./components/AppProviders";
import { ChatHeader } from "./components/ChatHeader";
import { ChatTimeline } from "./components/ChatTimeline";
import { BackgroundIndicator } from "./components/BackgroundIndicator";
import { BackgroundTasks } from "./components/BackgroundTasks";
import { CommandPalette } from "./components/CommandPalette";
import { Composer } from "./components/Composer";
import { ConfirmDialog, PromptDialog } from "./components/ConfirmDialog";
import { ContextMenu, type MenuRequest } from "./components/ContextMenu";
import { ExitConfirm } from "./components/ExitConfirm";
import { LowDiskNotice } from "./components/LowDiskNotice";
import { MetricsPanel } from "./components/MetricsPanel";
import { ModelsDialog } from "./components/ModelsDialog";
import { NewsFeed } from "./components/NewsFeed";
import { ModeStyles } from "./components/ModeStyles";
import { EmptyState } from "./components/EmptyState";
import { buildPaletteCommands } from "./components/paletteMenus";
import { PermissionDialog, type RememberChoice } from "./components/PermissionDialog";
import { PlanBanner } from "./components/PlanBanner";
import { PlanDismissConfirm } from "./components/PlanDismissConfirm";
import { PlanViewer } from "./components/PlanViewer";
import { PreviewPanel } from "./components/PreviewPanel";
import { ProjectDialog } from "./components/ProjectDialog";
import { ProvidersDialog } from "./components/ProvidersDialog";
import { ResearchViewer } from "./components/ResearchViewer";
import { SIDEBAR_DEFAULT, Sidebar, clampSidebarWidth } from "./components/Sidebar";
import { StatusBar } from "./components/StatusBar";
import { StopBanner } from "./components/StopBanner";
import type { VoiceControls } from "./components/VoiceInput";
import { useTheme } from "./design-system/ThemeProvider";
import { useBackendInfo, useBudgetPreview } from "./hooks/useBackendInfo";
import { useChatMenus, type ChatDialog } from "./hooks/useChatMenus";
import { EditReviewContext, useEditReview } from "./hooks/useEditReview";
import { useEmbedHost } from "./hooks/useEmbedHost";
import { useModelCatalog } from "./hooks/useModelCatalog";
import { usePersistentState } from "./hooks/usePersistentState";
import { usePlans } from "./hooks/usePlans";
import { useProjects } from "./hooks/useProjects";
import { useRunActions, useRunInsights } from "./hooks/useRunInsights";
import { useTransientNote } from "./hooks/useTransientNote";
import { useSessionStream } from "./hooks/useSessionStream";
import { useSessionsStatus } from "./hooks/useSessionsStatus";
import { useShortcuts } from "./hooks/useShortcuts";
import { probeAudioDuration, useVoiceRecorder, type RecordedClip } from "./hooks/useVoiceRecorder";
import {
  appendDictation,
  blobToDataUrl,
  dictationModel,
  isCapturing,
  transcribeErrorMessage,
  type PendingAudio,
  type VoiceMode,
} from "./lib/audio";
import { AUTO_MODEL, findPickerModel, isAutoModel } from "./lib/models";
import { lastWrittenHtml } from "./lib/preview";
import {
  DECISION_CLOSED_NOTE,
  DecisionClosedError,
  defaultApiBase,
  listResearchReports,
  refreshIndex,
  rejectPlan,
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
import { submitMessage } from "./lib/sendMessage";
import {
  ApiError,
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
import { wireMessagesToTimeline, type AudioRef, type TimelineItem } from "./lib/timeline";
import type { WireChat } from "./lib/api";

const ACTIVE_CHAT_KEY = "codeagents.activeChat";
const PLAN_TOOLS = new Set(["create_plan", "patch_plan", "mark_step"]);
const PLACEHOLDER_TITLES = new Set(["", "New chat", "Untitled chat"]);

type DialogState = ChatDialog | null;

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
  const [audioClips, setAudioClips] = useState<PendingAudio[]>([]);
  const clipCounter = useRef(0);
  const [defaultModel, setDefaultModel] = usePersistentState<string>("codeagents.model", "");
  const [unseen, setUnseen] = useState<ReadonlySet<string>>(() => new Set());
  const [dismissedDecision, setDismissedDecision] = useState<string | null>(null);
  const [composerNote, showNote] = useTransientNote();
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

  const draftKeyRef = useRef(draftKey);
  draftKeyRef.current = draftKey;

  useEffect(() => {
    setFiles([]);
    setAudioClips([]);
    setDismissedDecision(null);
  }, [draftKey]);

  // ── backend extras (old endpoints) ─────────────────────────────────
  const {
    healthOk,
    serverVersion,
    models,
    modesVersion,
    loadedOllamaModels,
    toolsByMode,
    refreshModels,
  } = useBackendInfo(base, mock);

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
    dropChat,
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

  // Set below, once ``startDraft`` exists.
  const chatMissingRef = useRef<(chatId: string) => void>(() => undefined);
  const {
    run,
    chat,
    chatError,
    connection,
    wake,
    reload: reloadActiveChat,
  } = useSessionStream(api, store, activeChatId, {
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
    onChatMissing: (chatId: string) => chatMissingRef.current(chatId),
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
  const sendError = errorByKey[draftKey] ?? (activeChatId && !chat ? chatError : null);

  // ── models by provider + who can listen ────────────────────────────
  const catalog = useModelCatalog(api, { healthOk, inference: models, model });
  const refreshCatalog = catalog.refresh;
  const pickedModel = findPickerModel(catalog.groups, model);
  const audioDecision = catalog.decision;
  const [voicePref, setVoicePref] = useState<{ model: string; mode: VoiceMode } | null>(null);
  // The user's choice holds for the model it was made for; otherwise the
  // mic follows the model (voice message if it can listen, else dictation).
  const preferred = voicePref && voicePref.model === model ? voicePref.mode : audioDecision.defaultMode;
  const voiceMode: VoiceMode =
    preferred === "dictation" && !audioDecision.dictationAvailable ? "voice" : preferred;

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
  const echoAudio: AudioRef[] = merged.echoAudio;
  const echoRunId = run?.runId ?? "run";
  const echoMode = run?.mode ?? undefined;
  const echoItem = useMemo<TimelineItem | null>(
    () =>
      echoText || echoAudio.length > 0
        ? {
            id: `echo-${echoRunId}`,
            kind: "message",
            role: "user",
            text: echoText ?? "",
            attachments: [],
            ...(echoAudio.length > 0 ? { audio: echoAudio } : {}),
            mode: echoMode,
          }
        : null,
    [echoAudio, echoMode, echoRunId, echoText],
  );
  const audioSrc = useCallback(
    (attachmentId: string, opts?: { wav?: boolean }) =>
      activeChatId ? api.attachmentUrl(activeChatId, attachmentId, opts) : "",
    [activeChatId, api],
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
  const [newsOpen, setNewsOpen] = useState(false);
  const [backgroundOpen, setBackgroundOpen] = useState(false);
  const [backgroundVersion, setBackgroundVersion] = useState(0);
  const [providersOpen, setProvidersOpen] = useState(false);
  const [modelsOpen, setModelsOpen] = useState(false);
  const [modelsVersion, setModelsVersion] = useState(0);
  const [previewOpen, setPreviewOpen] = usePersistentState<boolean>("codeagents.previewOpen", false);
  const [exitOpen, setExitOpen] = useState(false);
  const [shuttingDown, setShuttingDown] = useState(false);
  const [dialog, setDialog] = useState<DialogState>(null);
  const [menu, setMenu] = useState<MenuRequest | null>(null);
  const permissionVisible = !!pendingTool && pendingTool.decision_id !== dismissedDecision;
  const modalOpen =
    paletteOpen ||
    metricsOpen ||
    newsOpen ||
    backgroundOpen ||
    providersOpen ||
    modelsOpen ||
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

  // Accept / reject on diff cards; the newest page the agent wrote → preview.
  const editReview = useEditReview(base, activeChatId, timelineItems, {
    disabled: mock,
    refreshKey: running,
  });
  const previewSuggested = useMemo(
    () => (previewOpen ? lastWrittenHtml(timelineItems) : null),
    [previewOpen, timelineItems],
  );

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
    async (
      text: string,
      opts: { mode?: SessionMode; withFiles?: boolean; clips?: PendingAudio[] } = {},
    ) => {
      const key = draftKey;
      const attach = opts.withFiles ? files : [];
      const clips = opts.clips ?? [];
      const trimmed = text.trim();
      if (!trimmed && attach.length === 0 && clips.length === 0) return { ok: false, key };
      const sendMode = opts.mode ?? mode;
      const sendModel = model || AUTO_MODEL;
      setErrorFor(key, null);
      let chatId = activeChatId;
      try {
        // The chat is created first: files and recordings belong to it (and
        // files must land in its project, not the server's workspace).
        const sent = await submitMessage(
          {
            api,
            createChat: async () => {
              const projectId = draftProjectId;
              if (!projectId) throw new Error("Create a project first (New project in the sidebar).");
              const created = await createChat(projectId, {
                title: "New chat",
                mode: sendMode,
                ...(sendModel ? { model: sendModel } : {}),
              });
              chatId = created.id;
              pendingTitles.current.set(created.id, {
                prompt: trimmed || attach.map((f) => f.name).join(", ") || "Voice message",
                model: sendModel,
              });
              setModeByKey((cur) => ({ ...cur, [created.id]: sendMode }));
              if (sendModel) setModelByKey((cur) => ({ ...cur, [created.id]: sendModel }));
              setActiveChatId(created.id);
              return created.id;
            },
          },
          { chatId, text: trimmed, files: attach, clips, mode: sendMode, model: sendModel },
        );
        chatId = sent.chatId;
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
      createChat,
      draftKey,
      draftProjectId,
      files,
      mode,
      model,
      patchChat,
      setErrorFor,
      wake,
    ],
  );

  const send = useCallback(
    async (extraClips: PendingAudio[] = []) => {
      if (running) return;
      const key = draftKey;
      const text = drafts[key] ?? "";
      const clips = [...audioClips, ...extraClips];
      if (!text.trim() && files.length === 0 && clips.length === 0) return;
      // Clear optimistically; restore the text if sending failed.
      setDrafts((cur) => ({ ...cur, [key]: "" }));
      const sentFiles = files;
      setFiles([]);
      setAudioClips([]);
      setSending(true);
      const result = await sendText(text, { withFiles: true, clips }).finally(() =>
        setSending(false),
      );
      if (!result.ok) {
        // Put the text back where the user will see it (the freshly created
        // chat if the chat was created but the message was refused).
        setDrafts((cur) => (cur[result.key] ? cur : { ...cur, [result.key]: text }));
        if (result.key === key) setFiles((cur) => (cur.length ? cur : sentFiles));
        // Recordings can't be re-made: keep them wherever the user now is.
        if (clips.length && draftKeyRef.current === result.key) {
          setAudioClips((cur) => [...clips, ...cur.filter((c) => !clips.includes(c))]);
        }
      }
    },
    [audioClips, draftKey, drafts, files, running, sendText],
  );
  const sendRef = useRef(send);
  sendRef.current = send;

  // ── after a run: why it stopped, speed/context, run it again ───────
  const insights = useRunInsights(run, chat);
  const [modelPickerRequest, setModelPickerRequest] = useState(0);
  const markStarted = useCallback(
    (chatId: string) => {
      patchChat(chatId, { status: "running", updated_at: new Date().toISOString() });
      wake(chatId);
    },
    [patchChat, wake],
  );
  const runActions = useRunActions({
    api,
    chatId: activeChatId,
    chat,
    mode,
    model,
    reload: reloadActiveChat,
    onStarted: markStarted,
    sendText,
  });
  const transcriptEdit = useMemo(
    () => (activeChatId && !running ? { submit: runActions.submitTranscript } : null),
    [activeChatId, runActions.submitTranscript, running],
  );

  // ── microphone: voice messages and dictation ───────────────────────
  const composerDisabled = !activeChatId && !draftProjectId;
  const hasStt = !!catalog.audio?.stt;
  const voiceCtx = useRef({ running, composerDisabled, model, canListen: audioDecision.canListen, hasStt });
  voiceCtx.current = { running, composerDisabled, model, canListen: audioDecision.canListen, hasStt };

  const newClipKey = useCallback(() => {
    clipCounter.current += 1;
    return `clip-${clipCounter.current}`;
  }, []);

  const onClip = useCallback(
    async (clip: RecordedClip) => {
      if (clip.mode === "dictation") {
        const key = draftKeyRef.current;
        const { model: selected, canListen, hasStt } = voiceCtx.current;
        const transcriber = dictationModel({ selected, canListen, hasStt });
        let text: string;
        try {
          const result = await api.transcribe({
            content_base64: await blobToDataUrl(clip.blob, clip.mime),
            filename: clip.filename,
            mime: clip.mime,
            // The server's STT engine, else a selected model that can listen.
            ...(transcriber ? { model: transcriber } : {}),
          });
          text = result.text;
        } catch (e) {
          if (!(e instanceof ApiError)) throw new Error(errorText(e));
          // The catalog was stale (models went away): re-ask who can listen.
          if (e.status === 503 || e.code === "model_cannot_listen") refreshCatalog();
          throw new Error(transcribeErrorMessage(e.status, e.code, e.message));
        }
        if (!text.trim()) throw new Error("Nothing was recognised in the recording.");
        setDrafts((cur) => ({ ...cur, [key]: appendDictation(cur[key] ?? "", text) }));
        focusComposer();
        return;
      }
      const pending: PendingAudio = {
        key: newClipKey(),
        file: new File([clip.blob], clip.filename, { type: clip.mime }),
        durationS: clip.durationMs / 1000,
        recorded: true,
      };
      const { running: busy, composerDisabled: blocked } = voiceCtx.current;
      if (busy || blocked) {
        // Sent with the next message.
        setAudioClips((cur) => [...cur, pending]);
        return;
      }
      void sendRef.current([pending]);
    },
    [api, focusComposer, newClipKey, refreshCatalog],
  );

  const recorder = useVoiceRecorder({ embedded, onClip });
  const startRecording = recorder.start;
  const voice = useMemo<VoiceControls>(
    () => ({
      support: recorder.support,
      state: recorder.state,
      elapsed: recorder.elapsed,
      mode: voiceMode,
      decision: audioDecision,
      onModeChange: (m) => setVoicePref({ model, mode: m }),
      onStart: () => startRecording(voiceMode),
      onStop: recorder.stop,
      onCancel: recorder.cancel,
    }),
    [
      audioDecision,
      model,
      recorder.cancel,
      recorder.elapsed,
      recorder.state,
      recorder.stop,
      recorder.support,
      startRecording,
      voiceMode,
    ],
  );
  const micBusy = isCapturing(recorder.state) || recorder.state.phase === "processing";
  const voiceNote =
    audioDecision.canListen !== false
      ? null
      : audioClips.length > 0
        ? audioDecision.attachedHint
        : voiceMode === "voice" && (audioDecision.dictationAvailable || micBusy)
          ? audioDecision.hint
          : null;
  const recorderError = recorder.state.phase === "error" ? recorder.state.message : null;
  const error = recorderError ?? sendError;

  const addAudioFiles = useCallback(
    (picked: File[]) => {
      const added = picked.map<PendingAudio>((file) => ({
        key: newClipKey(),
        file,
        durationS: null,
        recorded: false,
      }));
      setAudioClips((cur) => [...cur, ...added]);
      for (const clip of added) {
        void probeAudioDuration(clip.file).then((d) => {
          if (d !== null) {
            setAudioClips((cur) => cur.map((c) => (c.key === clip.key ? { ...c, durationS: d } : c)));
          }
        });
      }
    },
    [newClipKey],
  );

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
    async (decisionId: string, approved: boolean, remember?: RememberChoice) => {
      const chatId = activeChatRef.current;
      if (!chatId) return;
      // Optimistic: the card goes back to "running" and receives the
      // result (or the rejection) from the stream.
      store.resolvePending(chatId, decisionId, true);
      try {
        await api.confirmTool(decisionId, approved, remember?.remember ?? false, remember?.pattern);
      } catch (e) {
        if (e instanceof DecisionClosedError) {
          // Cancelled, expired or answered elsewhere: nothing to report.
          setDismissedDecision(decisionId);
          showNote(DECISION_CLOSED_NOTE);
          return;
        }
        setErrorFor(chatId, `Couldn't deliver the decision: ${errorText(e)}`);
      }
    },
    [api, setErrorFor, showNote, store],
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
  // ``DELETE /chats/{id}`` is not broadcast, so a chat deleted in another
  // window shows up here as a 404: drop it from the list and close it.
  chatMissingRef.current = (chatId: string) => {
    const hit = findChat(dataRef.current, chatId);
    dropChat(chatId);
    onChatDeleted(chatId, hit?.chat.project_id ?? draftProjectId);
  };

  // …and re-list the open project's chats whenever the window comes back
  // (cheap; throttled). If the open chat vanished from the list, confirm
  // with ``GET /chats/{id}`` — its 404 closes it.
  const focusRefresh = useRef({ at: 0, groupKey: "", chatId: "" });
  const reloadActiveRef = useRef(reloadActiveChat);
  reloadActiveRef.current = reloadActiveChat;
  focusRefresh.current.groupKey =
    (activeHit ? activeHit.groupKey : activeChatId ? null : draftProjectId) ?? "";
  focusRefresh.current.chatId = activeHit ? activeHit.chat.id : "";
  useEffect(() => {
    const onFocus = () => {
      if (document.visibilityState === "hidden") return;
      const cur = focusRefresh.current;
      const now = Date.now();
      if (!cur.groupKey || now - cur.at < 2000) return;
      cur.at = now;
      const { groupKey, chatId } = cur;
      void refreshGroup(groupKey).then((list) => {
        if (list && chatId && activeChatRef.current === chatId && !list.some((c) => c.id === chatId)) {
          void reloadActiveRef.current();
        }
      });
    };
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onFocus);
    return () => {
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onFocus);
    };
  }, [refreshGroup]);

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
        modelGroups: catalog.groups,
        themeSetting: theme.themeSetting,
        allPlans,
        toolsByMode,
        reports,
        embedded,
        sidebarCollapsed,
        previewOpen,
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
          openNews: () => setNewsOpen(true),
          openBackground: () => setBackgroundOpen(true),
          openProviders: () => setProvidersOpen(true),
          openModels: () => setModelsOpen(true),
          togglePreview: () => setPreviewOpen((v) => !v),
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
      catalog.groups,
      chatProjectId,
      deleteChatDialog,
      draftKey,
      embedded,
      groups,
      mode,
      model,
      openChat,
      previewOpen,
      refreshPlans,
      renameChatDialog,
      reports,
      setDefaultModel,
      setPreviewOpen,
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
          modelGroups={catalog.groups}
          modelPickerOpenRequest={modelPickerRequest}
          onModeChange={(m) => setModeByKey((cur) => ({ ...cur, [draftKey]: m }))}
          onModelChange={(m) => {
            setModelByKey((cur) => ({ ...cur, [draftKey]: m }));
            setDefaultModel(m);
          }}
          onNewChat={embedded && viewProjectId ? () => startDraft(viewProjectId) : null}
          onRename={activeChatId ? () => renameChatDialog(activeChatId, title) : null}
          onStop={() => void cancelRun()}
          onToggleSidebar={() => setSidebarCollapsed(false)}
          onTogglePreview={() => setPreviewOpen((v) => !v)}
          previewOpen={previewOpen}
          projectName={viewProject?.name ?? null}
          cwd={metaString(chat, "cwd") || null}
          extraControls={
            <BackgroundIndicator
              base={base}
              disabled={mock}
              onOpen={() => setBackgroundOpen(true)}
              refreshKey={backgroundVersion}
            />
          }
          projectPath={viewProject?.root || metaString(chat, "workspace") || null}
          running={running}
          showSidebarToggle={!embedded && sidebarCollapsed}
          title={title}
        />
        <div className="chat-body">
          <LowDiskNotice
            base={base}
            disabled={mock}
            onManage={() => setModelsOpen(true)}
            refreshKey={modelsVersion}
          />
          <PlanBanner
            building={buildingPlanId}
            onBuild={(plan) => void handleBuildPlan(plan)}
            onDismiss={(plan) => setPlanDismiss(plan)}
            onView={(plan) => setPlanViewer(plan)}
            plans={plans}
          />
          <EditReviewContext.Provider value={editReview}>
            <ChatTimeline
              audioSrc={audioSrc}
              emptyState={emptyState}
              items={timelineItems}
              key={activeChatId ?? `draft-${draftProjectId ?? ""}`}
              onApproveTool={approveTool}
              onOpenFile={embedded ? onOpenFile : undefined}
              onRejectTool={rejectTool}
              transcriptEdit={transcriptEdit}
              footer={
                <StopBanner
                  onContinue={runActions.continueRun}
                  onRetry={runActions.retryLast}
                  onSwitchModel={() => setModelPickerRequest((n) => n + 1)}
                  outcome={running ? null : insights.outcome}
                />
              }
            />
          </EditReviewContext.Provider>
        </div>
        <Composer
          audioClips={audioClips}
          canSend={
            !running && (input.trim().length > 0 || files.length > 0 || audioClips.length > 0)
          }
          compact={embedded}
          disabled={composerDisabled}
          error={error}
          files={files}
          input={input}
          inputRef={composerRef}
          mode={mode}
          notice={composerNote}
          onAddAudio={addAudioFiles}
          onDismissError={() =>
            recorderError ? recorder.dismissError() : setErrorFor(draftKey, null)
          }
          onFilesChange={setFiles}
          onInputChange={(value) => setDrafts((cur) => ({ ...cur, [draftKey]: value }))}
          onRemoveAudio={(key) => setAudioClips((cur) => cur.filter((c) => c.key !== key))}
          onSend={() => void send()}
          onStop={() => void cancelRun()}
          running={running}
          voice={voice}
          voiceNote={voiceNote}
        />
        <StatusBar
          budget={budget}
          healthOk={healthOk}
          model={model || undefined}
          modelLoading={(() => {
            // Only local models load into Ollama; match by runtime name.
            const runtime = pickedModel?.runtimeName ?? (isAutoModel(model) ? "" : model);
            return (
              !!runtime &&
              pickedModel?.locality !== "cloud" &&
              loadedOllamaModels.length > 0 &&
              !loadedOllamaModels.some((m) => m === runtime || m.startsWith(`${runtime}:`))
            );
          })()}
          serverVersion={serverVersion}
          streaming={running}
          streamingMode={run?.mode ?? mode}
          usage={run?.usage ?? null}
          turn={insights.turn}
          slowNotice={insights.slowNotice}
        />
      </main>
      {previewOpen ? (
        <PreviewPanel
          base={base}
          chatId={mock ? null : activeChatId}
          onClose={() => setPreviewOpen(false)}
          suggested={previewSuggested}
        />
      ) : null}

      {permissionVisible && pendingTool ? (
        <PermissionDialog
          chatTitle={title}
          onApprove={(choice) => answerTool(pendingTool.decision_id, true, choice)}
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
      {newsOpen ? (
        <NewsFeed
          base={base}
          onClose={() => setNewsOpen(false)}
          onOpenSchedule={() => {
            setNewsOpen(false);
            setBackgroundOpen(true);
          }}
        />
      ) : null}
      {backgroundOpen ? (
        <BackgroundTasks
          base={base}
          onClose={() => {
            setBackgroundOpen(false);
            setBackgroundVersion((v) => v + 1);
          }}
        />
      ) : null}
      {providersOpen ? <ProvidersDialog api={api} onClose={() => setProvidersOpen(false)} /> : null}
      {modelsOpen ? (
        <ModelsDialog
          base={base}
          onChanged={() => {
            refreshModels();
            refreshCatalog();
          }}
          onClose={() => {
            setModelsOpen(false);
            setModelsVersion((v) => v + 1);
          }}
        />
      ) : null}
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
