import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { BackgroundTasks, MetricsPanel, ModelsDialog, NewsFeed, ProvidersDialog, ObservationWidget } from "./components/DeferredPanels";
import { AppProviders } from "./components/AppProviders";
import { ChatHeader } from "./components/ChatHeader";
import { ChatTimeline } from "./components/ChatTimeline";
import { BackgroundIndicator } from "./components/BackgroundIndicator";
// Panel styles share selectors with the shell. Keep their cascade independent of open order.
import "./components/OverlayPanel.css";
import "./components/NewsFeed.css";
import "./components/ArchitectureMap.css";
import "./components/ObservationWidget.css";
import { CommandPalette } from "./components/CommandPalette";
import { Composer } from "./components/Composer";
import { DockLayout } from "./components/DockLayout";
import { ConfirmDialog, PromptDialog } from "./components/ConfirmDialog";
import { ContextMenu, type MenuRequest } from "./components/ContextMenu";
import { ExitConfirm } from "./components/ExitConfirm";
import { LowDiskNotice } from "./components/LowDiskNotice";
import { ModeStyles } from "./components/ModeStyles";
import { EmptyState } from "./components/EmptyState";
import { buildPaletteCommands } from "./components/paletteMenus";
import { PermissionDialog, type RememberChoice } from "./components/PermissionDialog";
import { PlanBanner } from "./components/PlanBanner";
import { PlanViewer } from "./components/PlanViewer";
import { PreviewPanel } from "./components/PreviewPanel";
import { ProjectDialog } from "./components/ProjectDialog";
import { ResearchViewer } from "./components/ResearchViewer";
import { SIDEBAR_DEFAULT, Sidebar, clampSidebarWidth } from "./components/Sidebar";
import { InferencePanel } from "./components/InferencePanel";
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
import { useChatReasoning } from "./hooks/useChatReasoning";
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
  listResearchReports,
  refreshIndex,
  type Plan,
  type ResearchReport,
} from "./lib/api";
import { hasNativeFeature, installBridge } from "./lib/bridge";
import { appendInsertedText, resolveFilePath, type EmbedParams, type FileRef } from "./lib/embed";
import {
  isRunActive,
  mergePersistedWithRun,
  pendingToolOf,
  type ChatRunState,
} from "./lib/runState";
import { RunStore } from "./lib/runStore";
import { parsePermissionSelections, type PermissionLevel } from "./lib/agentPermissions";
import { submitMessage } from "./lib/sendMessage";
import {
  ApiError,
  BusyError,
  SESSION_MODES,
  normalizeMode,
  type Project,
  type RunEvent,
  type SendMessageBody,
  type SessionMode,
  type SessionStatus,
  type SessionsApi,
  type SessionsEvent,
} from "./lib/sessionsApi";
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

const INTERRUPT_NOTE = "Follow-up accepted.";
const QUEUED_NOTE = "Queued after the current reply.";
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

type AppProps = { params: EmbedParams; api: SessionsApi; base: string; mock: boolean };

function AppInner({ params, api, base, mock }: AppProps) {
  const embedded = params.embed !== null;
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
  const [sidebarWidth] = usePersistentState<number>(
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
  // Keep the storage key so the legacy boolean map can be migrated in place.
  const [permissionByKey, setPermissionByKey] = usePersistentState<Record<string, PermissionLevel>>(
    "codeagents.fullAccessByKey",
    {},
    parsePermissionSelections,
  );
  const [permissionSaving, setPermissionSaving] = useState(false);
  const selectedPermission = Object.hasOwn(permissionByKey, draftKey) ? permissionByKey[draftKey] : "default";
  const [modeByKey, setModeByKey] = useState<Record<string, SessionMode>>({});
  const [modelByKey, setModelByKey] = useState<Record<string, string>>({});
  const [errorByKey, setErrorByKey] = useState<Record<string, string>>({});
  const [files, setFiles] = useState<File[]>([]);
  const [audioClips, setAudioClips] = useState<PendingAudio[]>([]);
  const attachmentDraftKey = useRef(draftKey);
  const failedAttachments = useRef(new Map<string, { files: File[]; clips: PendingAudio[] }>());
  const clipCounter = useRef(0);
  const [defaultModel, setDefaultModel] = usePersistentState<string>("codeagents.model", "");
  const [unseen, setUnseen] = useState<ReadonlySet<string>>(() => new Set());
  const [dismissedDecision, setDismissedDecision] = useState<string | null>(null);
  const [composerNote, showNote] = useTransientNote();
  const [queuedReceipt, setQueuedReceipt] = useState<{ chatId: string; runId: string } | null>(null);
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
    attachmentDraftKey.current = draftKey;
    const restored = failedAttachments.current.get(draftKey);
    failedAttachments.current.delete(draftKey);
    setFiles(restored?.files ?? []);
    setAudioClips(restored?.clips ?? []);
    setDismissedDecision(null);
  }, [draftKey]);

  // ── backend extras (old endpoints) ─────────────────────────────────
  const {
    healthOk,
    serverVersion,
    models,
    modesVersion,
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
    createProject: allocateProject,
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
        ev.type === "tool_result" &&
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
    normalizeMode(metaString(chat, "mode") || activeSummary?.mode);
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
  const { effort: reasoningEffort, clearDraft: clearDraftReasoning, control: reasoningControl } = useChatReasoning(
    api, model, draftKey, activeChatId, chat, catalog.providers, reloadActiveChat, setErrorFor,
  );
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

  // Drop a remembered chat that no longer exists.
  useEffect(() => {
    if (!projects.loaded || projects.error) return;
    if (activeChatId && chatError && !findChat(data, activeChatId)) {
      setActiveChatId(null);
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
  const fetchImage = useMemo(() => activeChatId
    ? (id: string, signal: AbortSignal) => api.fetchAttachment(activeChatId, id, signal)
    : null, [activeChatId, api]);
  const fetchWorkspaceImage = useMemo(() => activeChatId
    ? (path: string, signal: AbortSignal) => api.fetchWorkspaceImage(activeChatId, path, signal)
    : null, [activeChatId, api]);
  const liveItems = merged.liveItems;
  const timelineItems = useMemo<TimelineItem[]>(() => {
    if (!activeChatId) return [];
    return echoItem
      ? [...persistedItems, echoItem, ...liveItems]
      : [...persistedItems, ...liveItems];
  }, [activeChatId, echoItem, liveItems, persistedItems]);

  // ── plans ──────────────────────────────────────────────────────────
  const checklistMode = isRunActive(run) ? normalizeMode(run?.mode ?? mode) : mode;
  const { plans, allPlans, refresh: refreshPlans } = usePlans(base, mock, activeChatId, checklistMode);
  const refreshPlansRef = useRef(refreshPlans);
  refreshPlansRef.current = refreshPlans;
  const [stepsOpen, setStepsOpen] = usePersistentState("codeagents.stepsOpen", true);
  const [planViewer, setPlanViewer] = useState<Plan | null>(null);

  // ── research reports (palette → viewer) ────────────────────────────
  const [reports, setReports] = useState<ResearchReport[]>([]);
  const [activeResearchId, setActiveResearchId] = useState<string | null>(null);

  // ── overlays ───────────────────────────────────────────────────────
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [observationsOpen, setObservationsOpen] = usePersistentState("codeagents.observationsOpen", false);
  const [metricsOpen, setMetricsOpen] = useState(false);
  const [inferenceOpen, setInferenceOpen] = usePersistentState("codeagents.inferenceOpen", window.innerWidth >= 1100);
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
      setDraftProjectId(projectId);
      setPermissionByKey((cur) => ({ ...cur, [`new:${projectId ?? ""}`]: "default" }));
      if (projectId) {
        setCollapsedGroups((cur) => (cur[projectId] ? { ...cur, [projectId]: false } : cur));
      }
      focusComposer();
    },
    [focusComposer, setCollapsedGroups, setPermissionByKey],
  );

  const sendText = useCallback(
    async (
      text: string,
      opts: { whenBusy?: SendMessageBody["when_busy"]; withFiles?: boolean; clips?: PendingAudio[] } = {},
    ) => {
      let recoveryKey = draftKey;
      const attach = opts.withFiles ? files : [];
      const clips = opts.clips ?? [];
      const trimmed = text.trim();
      if (!trimmed && attach.length === 0 && clips.length === 0) return { ok: false, key: recoveryKey };
      const sendMode = mode;
      const sendModel = model || AUTO_MODEL;
      setErrorFor(recoveryKey, null);
      let chatId = activeChatId;
      try {
        // The chat is created first: files and recordings belong to it (and
        // files must land in its project, not the server's workspace).
        const sent = await submitMessage(
          {
            api,
            createChat: async () => {
              let projectId = draftProjectId;
              if (!projectId) {
                const project = await allocateProject(null, trimmed.slice(0, 48) || undefined, "standalone-chat");
                projectId = project.id;
                const projectDraftKey = `new:${project.id}`;
                recoveryKey = projectDraftKey;
                setPermissionByKey((cur) => ({ ...cur, [projectDraftKey]: selectedPermission }));
                setDraftProjectId(project.id);
              }
              const created = await createChat(projectId, {
                title: "New chat",
                mode: sendMode,
                ...(sendModel ? { model: sendModel } : {}),
                ...(reasoningEffort !== null ? { reasoning_effort: reasoningEffort } : {}),
              });
              clearDraftReasoning();
              chatId = created.id;
              pendingTitles.current.set(created.id, {
                prompt: trimmed || attach.map((f) => f.name).join(", ") || "Voice message",
                model: sendModel,
              });
              setModeByKey((cur) => ({ ...cur, [created.id]: sendMode }));
              setPermissionByKey((cur) => ({ ...cur, [created.id]: selectedPermission }));
              if (sendModel) setModelByKey((cur) => ({ ...cur, [created.id]: sendModel }));
              setActiveChatId(created.id);
              return created.id;
            },
          },
          {
            chatId, whenBusy: opts.whenBusy, text: trimmed, files: attach, clips, mode: sendMode, model: sendModel,
            permissionLevel: selectedPermission,
          },
        );
        if (sent.chatId !== chatId) {
          setPermissionByKey((cur) => ({ ...cur, [sent.chatId]: selectedPermission }));
          setActiveChatId(sent.chatId);
          void refreshProjects();
        }
        chatId = sent.chatId;
        if (sent.queuedRunId) {
          wake(chatId);
          if (activeChatRef.current === chatId) {
            setQueuedReceipt({ chatId, runId: sent.queuedRunId });
            showNote(opts.whenBusy === "interrupt" ? INTERRUPT_NOTE : QUEUED_NOTE);
          }
          return { ok: true, key: chatId };
        }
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
        const key = chatId ?? recoveryKey;
        setErrorFor(key, message);
        return { ok: false, key };
      }
    },
    [
      activeChatId,
      allocateProject,
      refreshProjects,
      api,
      clearDraftReasoning,
      createChat,
      draftKey,
      draftProjectId,
      files,
      selectedPermission,
      setPermissionByKey,
      mode,
      model,
      reasoningEffort,
      patchChat,
      setErrorFor,
      showNote,
      wake,
    ],
  );

  const send = useCallback(
    async (extraClips: PendingAudio[] = [], whenBusy: SendMessageBody["when_busy"] = "interrupt") => {
      if (sending) return;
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
      const result = await sendText(text, { withFiles: true, clips, whenBusy }).finally(() =>
        setSending(false),
      );
      if (!result.ok) {
        // Put the text back where the user will see it (the freshly created
        // chat if the chat was created but the message was refused).
        setDrafts((cur) => (cur[result.key] ? cur : { ...cur, [result.key]: text }));
        if (sentFiles.length || clips.length) {
          if (attachmentDraftKey.current === result.key) {
            setFiles((cur) => [...sentFiles, ...cur.filter((f) => !sentFiles.includes(f))]);
            setAudioClips((cur) => [...clips, ...cur.filter((c) => !clips.includes(c))]);
          } else {
            failedAttachments.current.set(result.key, { files: sentFiles, clips });
          }
        }
      }
    },
    [audioClips, draftKey, drafts, files, sending, sendText],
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
    selectedPermission,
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
  const composerDisabled = !projects.loaded || !!projects.error;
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
    const chatId = activeChatId;
    if (!chatId) return;
    try {
      await api.cancelRun(chatId, run?.runId ?? undefined);
    } catch (e) {
      setErrorFor(chatId, `Couldn't cancel: ${errorText(e)}`);
    }
  }, [activeChatId, api, run?.runId, setErrorFor]);

  const undoQueuedMessage = async () => {
    if (!queuedReceipt) return;
    const { chatId, runId } = queuedReceipt;
    setQueuedReceipt(null);
    try {
      const cancelled = await api.cancelRun(chatId, runId);
      if (activeChatRef.current === chatId) showNote(cancelled ? "Message cancelled." : "Message already finished.");
    } catch (e) {
      setErrorFor(chatId, errorText(e));
    }
  };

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
    async (root: string | null, name?: string) => {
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
        newChat: () => startDraft(embedded ? viewProjectId : null),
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
    () => paletteOpen ? buildPaletteCommands({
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
          newChat: () => startDraft(embedded ? viewProjectId : null),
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
      }) : null,
    [
      paletteOpen,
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
      onNewProject={embedded ? null : () => setDialog({ kind: "project" })}
      project={viewProject}
    />
  );

  const resolvedModel = run?.progress?.model || insights.outcome?.model || undefined;
  const inferenceModel = resolvedModel || pickedModel?.runtimeName || model;
  const budget = useBudgetPreview(base, inferenceOpen && !mock, draftKey, inferenceModel, running);
  const panes = {
    projects: showSidebar ? (
      <Sidebar
        chatMenuItems={chatMenuItems}
        connected={status.connected}
        draftProjectId={activeChatId ? null : draftProjectId}
        error={projects.error}
        groups={groups}
        healthOk={healthOk}
        loaded={projects.loaded}
        onNewChat={startDraft}
        onNewProject={() => setDialog({ kind: "project" })}
        onOpenMenu={setMenu}
        onOpenPalette={() => setPaletteOpen(true)}
        onSelectChat={(c) => openChat(c.id)}
        onToggleGroup={(key) =>
          setCollapsedGroups((cur) => ({
            ...cur,
            [key]: !(cur[key] ?? key === NO_PROJECT),
          }))
        }
        projectMenuItems={projectMenuItems}
        serverVersion={serverVersion}
      />
    ) : null,
    plan: stepsOpen && plans.length ? <PlanBanner plans={plans} /> : null,
    inference: inferenceOpen ? (
      <InferencePanel
        base={base}
        inferenceHistory={insights.inferenceHistory}
        mock={mock}
        selectedModel={isAutoModel(model) ? (resolvedModel || model) : model}
        budget={budget}
        model={inferenceModel}
        pending={!!pendingTool}
        run={run}
        running={running}
        usage={insights.inferenceHistory.usageHistory.at(-1)?.usage ?? run?.usage ?? insights.outcome?.usage ?? null}
      />
    ) : null,
    preview: previewOpen ? (
      <PreviewPanel
        base={base}
        chatId={mock ? null : activeChatId}
        suggested={previewSuggested}
      />
    ) : null,
    observations: observationsOpen ? (
      <ObservationWidget
        base={mock ? undefined : base}
        chat={chat}
        chatId={activeChatId}
        chatModel={model}
        history={run?.sampleHistory}
        key={draftKey}
        modelGroups={catalog.groups}
        onSelectModel={(m) => setModelByKey((cur) => ({ ...cur, [draftKey]: m }))}
        resolvedModel={resolvedModel}
        samples={run?.activationSamples}
        settled={run?.settled ?? true}
      />
    ) : null,
  };

  const chatPane = (
    <main className="main-pane">
      <ChatHeader
        activePermissionLevel={isRunActive(run) && run?.mode === "agent" ? run.permissionLevel : undefined}
        awaiting={!!pendingTool}
        connection={connection}
        selectedPermission={selectedPermission}
        permissionSaving={permissionSaving || (sending && !run?.runId)}
        onPermissionChange={async (level) => {
          setPermissionSaving(true);
          try {
            if (activeChatId && isRunActive(run) && run?.runId && run.mode === "agent") {
              await api.setRunPermissions(activeChatId, run.runId, level);
            }
            setPermissionByKey((cur) => ({ ...cur, [draftKey]: level }));
          } catch (error) {
            setErrorFor(draftKey, `Couldn't change agent permissions: ${errorText(error)}`);
          } finally {
            setPermissionSaving(false);
          }
        }}
        mode={mode}
        model={model}
        modelGroups={catalog.groups}
        reasoning={reasoningControl}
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
          <>
            <BackgroundIndicator
              base={base}
              disabled={mock}
              onOpen={() => setBackgroundOpen(true)}
              refreshKey={backgroundVersion}
            />
            {!stepsOpen && plans.length > 0 && (
              <button className="ca-button" onClick={() => setStepsOpen(true)} title="Показать рабочие шаги" type="button">
                Рабочие шаги
              </button>
            )}
            <button aria-label="Наблюдения" aria-pressed={observationsOpen}
              className="icon-button" onClick={() => setObservationsOpen((v) => !v)}
              title="Наблюдения по чату и активации" type="button">
              <svg aria-hidden="true" viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.4">
                <path d="M4 4.5v7M5.5 4h7M5.5 8h5M5.5 12h7" />
                <circle cx="4" cy="4" r="1.5" /><circle cx="4" cy="12" r="1.5" />
              </svg>
            </button>
            <button
              aria-label="Инференс"
              aria-pressed={inferenceOpen}
              className="icon-button"
              onClick={() => setInferenceOpen((v) => !v)}
              title="Скорость, контекст и ресурсы"
              type="button"
            >
              <svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor">
                <path d="M2 12h12M3.5 10V7m4 3V3m4 7V5" strokeWidth="1.5" strokeLinecap="round" />
              </svg>
            </button>
          </>
        }
        projectPath={viewProject?.root || metaString(chat, "workspace") || null}
        running={running}
        runtimeBase={mock ? undefined : base}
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
        <EditReviewContext.Provider value={editReview}>
          <ChatTimeline
            audioSrc={audioSrc}
            fetchImage={fetchImage}
            fetchWorkspaceImage={fetchWorkspaceImage}
            awaitingModel={running && !pendingTool}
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
      {metaString(chat, "parent_chat_id") && (
        <button className="ca-button" type="button" onClick={() => openChat(metaString(chat, "parent_chat_id"))}>
          Return to original chat
        </button>
      )}
      <Composer
        audioClips={audioClips}
        canSend={
          !sending && (input.trim().length > 0 || files.length > 0 || audioClips.length > 0)
        }
        compact={embedded}
        disabled={composerDisabled}
        error={error}
        files={files}
        input={input}
        inputRef={composerRef}
        mode={mode}
        notice={(composerNote === QUEUED_NOTE || composerNote === INTERRUPT_NOTE)
          && queuedReceipt?.chatId !== activeChatId ? null : composerNote}
        onUndo={composerNote === QUEUED_NOTE && queuedReceipt?.chatId === activeChatId
          ? undoQueuedMessage : undefined}
        onAddAudio={addAudioFiles}
        onDismissError={() =>
          recorderError ? recorder.dismissError() : setErrorFor(draftKey, null)
        }
        onFilesChange={setFiles}
        onInputChange={(value) => setDrafts((cur) => ({ ...cur, [draftKey]: value }))}
        onRemoveAudio={(key) => setAudioClips((cur) => cur.filter((c) => c.key !== key))}
        onSend={() => void send()}
        onSendAfter={() => void send([], "after")}
        onStop={() => void cancelRun()}
        running={running}
        voice={voice}
        voiceNote={voiceNote}
      />
    </main>
  );

  return (
    <div className={`app-shell${embedded ? " embedded" : ""}`} data-mode={mode}>
      <ModeStyles version={modesVersion} />
      <DockLayout
        sidebarWidth={clampSidebarWidth(sidebarWidth)}
        closePane={{
          projects: () => setSidebarCollapsed(true),
          plan: () => setStepsOpen(false),
          inference: () => setInferenceOpen(false),
          preview: () => setPreviewOpen(false),
          observations: () => setObservationsOpen(false),
        }}
        panes={panes}
      >
        {chatPane}
      </DockLayout>

      {permissionVisible && pendingTool ? (
        <PermissionDialog
          chatTitle={title}
          onApprove={(choice) => answerTool(pendingTool.decision_id, true, choice)}
          onLater={() => setDismissedDecision(pendingTool.decision_id)}
          onReject={() => answerTool(pendingTool.decision_id, false)}
          pending={pendingTool}
        />
      ) : null}
      {paletteCommands && <CommandPalette commands={paletteCommands} onClose={() => setPaletteOpen(false)} />}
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
      {planViewer && <PlanViewer key={planViewer.id} base={base} onClose={() => setPlanViewer(null)}
        plan={allPlans.find(p => p.id === planViewer.id) ?? planViewer} />}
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

export default function App(props: AppProps) {
  return (
    <AppProviders>
      <AppInner {...props} />
    </AppProviders>
  );
}
