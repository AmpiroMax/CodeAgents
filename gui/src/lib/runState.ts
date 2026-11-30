/**
 * Pure bookkeeping for one chat's server-owned run, fed by
 * ``GET /chats/{id}/events?after=<seq>`` (docs/api-sessions-v2.md).
 *
 * - Events are applied in ``seq`` order; anything with ``seq <= lastSeq`` is
 *   a duplicate from a reconnect replay and is dropped — except an event of
 *   a run this chat has never seen: ``seq`` is per server process and starts
 *   again at 0 after a restart, so that is the new server's run, and the
 *   cursor rewinds to it. ``idle`` (which carries the server's latest
 *   ``seq``) moves the cursor either way for the same reason.
 * - ``run_start`` (or any event carrying an unseen ``run_id``) starts a fresh
 *   live timeline; ``run_end`` freezes it until the persisted history is
 *   reloaded (``settleRun``), after which only the persisted chat is shown.
 * - A ``tool_pending`` card is considered answered as soon as the run emits
 *   anything else: the agent blocks while waiting for the decision, so any
 *   further progress means some window approved or rejected it.
 */
import { readActivationSample, SAMPLE_LIMIT, type ActivationSample } from "./activationSample";
import { trackSampleHistory, type SampleHistory } from "./sampleHistory";
import type { WireMessage } from "./api";
import {
  INFERENCE_NOTICE_LENGTH,
  INFERENCE_NOTICE_LIMIT,
  INFERENCE_USAGE_LIMIT,
  appendInferenceRow,
  type InferenceNoticeRow,
  type UsageHistoryRow,
} from "./inferenceHistory";
import { inferenceProgress, isInferenceNotice, type InferenceProgress } from "./inferenceProgress";
import { normalizePermissionLevel, type PermissionLevel } from "./agentPermissions";
import { normalizeMode } from "./sessionModes";
import type { RunEvent } from "./sessionsApi";
import {
  appendStreamRow,
  audioRefFromBlock,
  audioRefsFromAttachments,
  blockPreview,
  applyRetract,
  contextUsageFromRow,
  pendingToolFromItem,
  RETRACT_EVENT_TYPES,
  retractFromRow,
  type AudioRef,
  type ContextUsageRow,
  type PendingTool,
  type TimelineItem,
} from "./timeline";

const NO_AUDIO: AudioRef[] = [];
const NO_RUNS: readonly string[] = [];
const MAX_SEEN_RUNS = 16;

export type RunPhase = "idle" | "running" | "ended";
export type RunEndStatus = "completed" | "cancelled" | "error";

export type ChatRunState = {
  chatId: string;
  /** ``seq`` of the last applied event — the ``after`` for the next connect. */
  lastSeq: number;
  runId: string | null;
  /** Runs applied so far (newest last, bounded), so a replayed event of an
   *  older run is never mistaken for a new server's run. */
  seenRunIds: readonly string[];
  phase: RunPhase;
  endStatus: RunEndStatus | null;
  userText: string | null;
  /** Recordings of the run's user message (``run_start.attachments``). */
  audio: AudioRef[];
  mode: string | null;
  model: string | null;
  permissionLevel?: PermissionLevel;
  items: TimelineItem[];
  usage: ContextUsageRow | null;
  progress?: InferenceProgress | null;
  inferenceModel?: string | null;
  activationSamples?: ActivationSample[];
  sampleHistory?: SampleHistory;
  usageHistory?: UsageHistoryRow[];
  inferenceNoticeRows?: InferenceNoticeRow[];
  inferenceNotices?: string[];
  /** True once the persisted history was reloaded after ``run_end``. */
  settled: boolean;
};

export function initialRunState(chatId: string): ChatRunState {
  return {
    chatId,
    lastSeq: 0,
    runId: null,
    seenRunIds: NO_RUNS,
    phase: "idle",
    endStatus: null,
    userText: null,
    audio: NO_AUDIO,
    mode: null,
    model: null,
    items: [],
    usage: null,
    settled: true,
  };
}

function seqOf(ev: RunEvent): number | null {
  const n = typeof ev.seq === "number" ? ev.seq : Number(ev.seq);
  return Number.isFinite(n) ? n : null;
}

function str(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function freshRun(state: ChatRunState, runId: string | null): ChatRunState {
  const seen =
    runId === null || state.seenRunIds.includes(runId)
      ? state.seenRunIds
      : [...state.seenRunIds, runId].slice(-MAX_SEEN_RUNS);
  return {
    ...state,
    runId,
    seenRunIds: seen,
    phase: "running",
    endStatus: null,
    userText: null,
    audio: NO_AUDIO,
    mode: null,
    model: null,
    items: [],
    usage: null,
    permissionLevel: undefined,
    progress: null,
    inferenceModel: null,
    activationSamples: undefined,
    inferenceNotices: [],
    settled: false,
  };
}

/** Pending cards → running (the run moved on, so the decision was made). */
export function resolvePendingItems(
  items: TimelineItem[],
  decisionId?: string,
  approved = true,
): TimelineItem[] {
  let changed = false;
  const next = items.map((item) => {
    if (
      item.kind === "tool" &&
      item.status === "pending" &&
      (decisionId === undefined || item.decisionId === decisionId)
    ) {
      changed = true;
      return { ...item, status: approved ? ("running" as const) : ("error" as const) };
    }
    return item;
  });
  return changed ? next : items;
}

/** Apply one event. Returns the same object when the event was ignored. */
export function applyRunEvent(
  state: ChatRunState,
  ev: RunEvent,
  now = Date.now(),
): ChatRunState {
  const seq = seqOf(ev);
  if (ev.type === "idle") {
    // ``idle`` carries the server's latest seq. One below our cursor means
    // the server restarted: rewind, or the next run's events (seq 1, 2, …)
    // would all be dropped as duplicates.
    return seq === null || seq === state.lastSeq ? state : { ...state, lastSeq: seq };
  }
  const runId = str(ev.run_id) || null;
  if (seq !== null && seq <= state.lastSeq) {
    // A duplicate (replayed after a reconnect) — unless it belongs to a run
    // we have never seen: then the server restarted, its seq began again at
    // 0, and this is its run. Follow it; the cursor rewinds to its seq.
    if (runId === null || runId === state.runId || state.seenRunIds.includes(runId)) {
      return state;
    }
  }
  let next: ChatRunState = seq !== null ? { ...state, lastSeq: seq } : { ...state };

  const sample = ev.type === "activation_sample" ? readActivationSample(ev) : null;
  next.sampleHistory = trackSampleHistory(state.sampleHistory, ev, runId ?? state.runId, seq, sample);
  if (ev.type === "ping") {
    return next;
  }

  if (ev.type === "run_start") {
    if (runId === null || runId !== state.runId || state.phase !== "running") {
      next = freshRun(next, runId);
    }
    next.userText = str(ev.user_text) || null;
    const audio = audioRefsFromAttachments(ev.attachments);
    next.audio = audio.length ? audio : NO_AUDIO;
    next.mode = ev.mode == null ? null : normalizeMode(ev.mode);
    next.model = str(ev.model) || null;
    next.permissionLevel = normalizePermissionLevel(ev.permission_level);
    return next;
  }
  // An event of a run we never saw start (e.g. we connected mid-run with a
  // stale cursor): treat it as the beginning of that run.
  if (runId !== null && runId !== state.runId) {
    next = freshRun(next, runId);
  } else if (next.phase !== "running" && ev.type !== "run_end") {
    next = { ...next, phase: "running", settled: false };
  }

  if (ev.type === "permissions_changed") {
    return { ...next, permissionLevel: normalizePermissionLevel(ev.permission_level) };
  }

  if (ev.type === "run_end") {
    const status = str(ev.status);
    const endStatus: RunEndStatus =
      status === "cancelled" || status === "error" ? status : "completed";
    let items = next.items.map((item) =>
      item.kind === "tool" && (item.status === "pending" || item.status === "running")
        ? {
            ...item,
            status: endStatus === "completed" ? ("done" as const) : ("error" as const),
            completedAt: item.completedAt ?? now,
          }
        : item,
    );
    if (endStatus === "cancelled") {
      items = [
        ...items,
        { id: `run-end-${seq ?? items.length}`, kind: "notice", level: "warn", message: "Run cancelled" },
      ];
    } else if (endStatus === "error" && !items.some((i) => i.kind === "error")) {
      items = [
        ...items,
        { id: `run-end-${seq ?? items.length}`, kind: "error", message: "Run failed" },
      ];
    }
    return { ...next, phase: "ended", endStatus, items };
  }

  if (ev.type === "activation_sample") {
    if (sample) {
      next.activationSamples = [...(next.activationSamples ?? []), sample].slice(-SAMPLE_LIMIT);
    }
    return next;
  }
  const progress = inferenceProgress(ev, now, next.progress ?? null);
  if (progress) return { ...next, progress, inferenceModel: progress.model };
  if (ev.type === "model_info" && typeof ev.model === "string" && ev.model) {
    next.inferenceModel = ev.model;
  }
  if (isInferenceNotice(ev) && typeof ev.message === "string" && ev.message.trim()) {
    const message = ev.message.slice(0, INFERENCE_NOTICE_LENGTH);
    const row = { runId: next.runId, seq, message };
    const inferenceNoticeRows = appendInferenceRow(next.inferenceNoticeRows, row, INFERENCE_NOTICE_LIMIT);
    return {
      ...next,
      inferenceNoticeRows,
      inferenceNotices: inferenceNoticeRows
        .filter(({ runId }) => runId === next.runId).map(({ message }) => message),
    };
  }
  const usage = contextUsageFromRow(ev);
  if (usage) {
    if (!usage.tool_schema_names && next.progress?.toolSchemaNames) {
      usage.tool_schema_names = next.progress.toolSchemaNames;
    }
    const row = { runId: next.runId, seq, model: next.inferenceModel ?? next.model, usage };
    const history = appendInferenceRow(next.usageHistory, row, INFERENCE_USAGE_LIMIT);
    return { ...next, usage, progress: null, usageHistory: history };
  }
  if (RETRACT_EVENT_TYPES.has(String(ev.type))) {
    // The loop re-sends a stalled request: what it streamed is void.
    return { ...next, items: applyRetract(next.items, retractFromRow(ev)) };
  }
  const items = ev.type === "tool_pending" ? next.items : resolvePendingItems(next.items);
  return { ...next, items: appendStreamRow(items, ev, now) };
}

/** Mark the run as reconciled with the persisted history. */
export function settleRun(state: ChatRunState): ChatRunState {
  if (state.phase === "running") {
    // Stream said ``idle`` while we believed a run was live: the run ended
    // while we were away and its buffer is gone.
    return { ...state, phase: "ended", settled: true };
  }
  return { ...state, settled: true };
}

/** Live items should be rendered (run in progress, or ended but the
 *  persisted history has not been reloaded yet). */
export function isLiveVisible(state: ChatRunState | null | undefined): boolean {
  return !!state && !state.settled;
}

export function isRunActive(state: ChatRunState | null | undefined): boolean {
  return !!state && state.phase === "running" && !state.settled;
}

export function pendingToolOf(state: ChatRunState | null | undefined): PendingTool | null {
  if (!isLiveVisible(state) || !state) return null;
  for (let i = state.items.length - 1; i >= 0; i -= 1) {
    const pending = pendingToolFromItem(state.items[i]!);
    if (pending) return pending;
  }
  return null;
}

function messageText(message: WireMessage): string {
  return message.content
    .map((block) => blockPreview(block).text)
    .filter(Boolean)
    .join("\n\n")
    .trim();
}

/**
 * Combine the persisted chat with the live run without duplicating anything.
 *
 * The server appends the user message to the stored chat before the run
 * starts (and may persist partial progress), so when the persisted history
 * already contains the run's user message we cut it right after that message
 * and let the live items render the rest. Otherwise the user's text and
 * recordings are echoed as a live item. A message matches when its text is
 * the run's ``user_text`` and it holds every recording of ``run_start``
 * (a voice-only message has empty text).
 */
export function mergePersistedWithRun(
  messages: WireMessage[],
  run: ChatRunState | null | undefined,
): {
  messages: WireMessage[];
  echoUserText: string | null;
  /** Recordings to show on the echoed user message (stable identity). */
  echoAudio: AudioRef[];
  liveItems: TimelineItem[];
} {
  if (!run || !isLiveVisible(run)) {
    return { messages, echoUserText: null, echoAudio: NO_AUDIO, liveItems: [] };
  }
  const userText = (run.userText ?? "").trim();
  const audioIds = run.audio.map((a) => a.attachmentId);
  if (!userText && audioIds.length === 0) {
    return { messages, echoUserText: null, echoAudio: NO_AUDIO, liveItems: run.items };
  }
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const m = messages[i]!;
    if (m.role === "user" && messageText(m) === userText && hasAudio(m, audioIds)) {
      return {
        messages: messages.slice(0, i + 1),
        echoUserText: null,
        echoAudio: NO_AUDIO,
        liveItems: run.items,
      };
    }
  }
  return { messages, echoUserText: userText || null, echoAudio: run.audio, liveItems: run.items };
}

function hasAudio(message: WireMessage, ids: Array<string | null>): boolean {
  if (ids.length === 0) return true;
  const present = new Set(message.content.map((b) => audioRefFromBlock(b)?.attachmentId ?? null));
  return ids.every((id) => present.has(id));
}

/** Exponential reconnect backoff: 250ms, 500ms, 1s, 2s, 4s, 5s, 5s… */
export function reconnectDelay(attempt: number): number {
  const n = Math.max(0, Math.floor(attempt));
  return Math.min(5000, 250 * 2 ** Math.min(n, 10));
}
