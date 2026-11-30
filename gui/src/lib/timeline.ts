import { extractDiffSummary, looksLikeToolError, parseToolObject, type DiffSummary } from "./toolPresentation";
export { FILE_WRITE_TOOLS, extractDiffSummary, fileWriteResult, looksLikeToolError, summarizeToolArgs,
  toolJsonDiff, type DiffSummary } from "./toolPresentation";
export { TOOL_SCHEMA_NAME_LIMIT, contextUsageFromRow, firstToolTiming, readContextUsage, tokenCounts,
  toolSchemaNames, usageFromMeta, type ContextUsageRow, type FirstToolTiming } from "./inferenceProgress";
import type { WireContent, WireMessage } from "./api";
import { normalizeMode } from "./sessionModes";
import type { StreamRow } from "./ndjson";

export type PendingTool = {
  decision_id: string;
  name: string;
  arguments: string;
  /** The server can remember this approval (exact command / tool / host). */
  remember_supported: boolean;
  /** A broader shell pattern the server offers to remember (``python3 -m pytest *``). */
  remember_pattern: string | null;
  warning: string;
};

/** A recording attached to a user message. ``attachmentId`` is ``null`` for
 *  file-backed audio that isn't a chat attachment (e.g. CLI ``--audio``):
 *  shown as a chip without a player. */
export type AudioRef = {
  attachmentId: string | null;
  name: string;
  durationS: number | null;
  mime: string;
  /** Speech-to-text transcript (the server transcribes voice messages). */
  transcript?: string;
  /** The user corrected the transcript (``meta.transcript_edited``). */
  transcriptEdited?: boolean;
};

export type TimelineItem =
  | {
      id: string;
      kind: "message";
      role: string;
      text: string;
      attachments: string[];
      /** Recordings (persisted ``{type: "audio"}`` items, or ``run_start.attachments``). */
      audio?: AudioRef[];
      mode?: string;
      /** The stored message's ``index`` (persisted messages only): what
       *  ``PATCH /chats/{id}/messages/{index}`` and ``…/rerun`` take. */
      messageIndex?: number;
    }
  | { id: string; kind: "assistant-live"; content: string }
  | { id: string; kind: "thinking"; content: string }
  | {
      id: string;
      kind: "tool";
      name: string;
      status: "running" | "done" | "pending" | "error";
      args: string;
      output: string;
      deltas: string;
      startedAt: number;
      completedAt?: number;
      diff?: DiffSummary;
      callId?: string;
      streamIndex?: number;
      decisionId?: string;
      warning?: string;
      rememberSupported?: boolean;
      rememberPattern?: string | null;
    }
  | { id: string; kind: "notice"; level: string; message: string; progress?: boolean }
  | { id: string; kind: "terminal"; sessionId: string; chunk: string }
  | {
      id: string;
      kind: "model";
      model: string;
      /** Why the router picked it (model "Auto", or a missing model swapped). */
      reason?: string;
      auto?: boolean;
    }
  | { id: string; kind: "transcript"; text: string; engine: string }
  | { id: string; kind: "done"; model: string; stopReason: string }
  | { id: string; kind: "error"; message: string };

function finiteOrNull(value: unknown): number | null {
  if (value === null || value === undefined || value === "") return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

/** A persisted ``{type: "audio", path, attachment_id, name, duration_s, mime}``
 *  item → ``AudioRef``; ``null`` for legacy inline-text audio. */
export function audioRefFromBlock(block: WireContent): AudioRef | null {
  if (block.type !== "audio") return null;
  const id = typeof block.attachment_id === "string" && block.attachment_id ? block.attachment_id : null;
  const path = typeof block.path === "string" && block.path ? block.path : null;
  if (!id && !path) return null;
  const fromPath = path ? path.replace(/\\/g, "/").split("/").pop() ?? "" : "";
  const ref: AudioRef = {
    attachmentId: id,
    name: (typeof block.name === "string" && block.name) || fromPath || "recording",
    durationS: finiteOrNull(block.duration_s),
    mime: typeof block.mime === "string" ? block.mime : "",
  };
  // On file-backed audio, ``audio`` is the transcript.
  if (typeof block.audio === "string" && block.audio.trim()) ref.transcript = block.audio.trim();
  const meta = block.meta;
  if (ref.transcript && meta && typeof meta === "object" && (meta as Record<string, unknown>).transcript_edited === true) {
    ref.transcriptEdited = true;
  }
  return ref;
}

/** ``run_start.attachments`` rows → ``AudioRef``s (unknown rows dropped). */
export function audioRefsFromAttachments(raw: unknown): AudioRef[] {
  if (!Array.isArray(raw)) return [];
  const out: AudioRef[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const a = item as Record<string, unknown>;
    if (typeof a.attachment_id !== "string" || !a.attachment_id) continue;
    if (a.kind !== undefined && a.kind !== "audio") continue;
    const ref: AudioRef = {
      attachmentId: a.attachment_id,
      name: (typeof a.name === "string" && a.name) || "recording",
      durationS: finiteOrNull(a.duration_s),
      mime: typeof a.mime === "string" ? a.mime : "",
    };
    if (typeof a.transcript === "string" && a.transcript.trim()) ref.transcript = a.transcript.trim();
    out.push(ref);
  }
  return out;
}

export function blockPreview(block: WireContent): { text: string; attachment?: string } {
  const ty = typeof block.type === "string" ? block.type : "";
  if (ty === "text" && typeof block.text === "string") {
    return { text: block.text };
  }
  if (ty === "audio") {
    // File-backed recordings render as players (no text); legacy items
    // carry their content as inline text.
    return { text: audioRefFromBlock(block) ? "" : typeof block.audio === "string" ? block.audio : "" };
  }
  if (ty === "thinking" && typeof block.thinking === "string") return { text: block.thinking };
  if (ty === "image" && typeof block.image === "string") return { text: "", attachment: `image: ${block.image}` };
  if (ty === "file") {
    const file = block.file as { path?: string; media_type?: string } | undefined;
    const suffix = file?.media_type ? ` (${file.media_type})` : "";
    return {
      text: "",
      attachment: file?.path ? `${file.path}${suffix}` : "file",
    };
  }
  if (ty === "function_call") {
    return {
      text: JSON.stringify(block.function_call ?? {}),
    };
  }
  return { text: `[${ty || "content"}]` };
}

type ToolCard = Extract<TimelineItem, { kind: "tool" }>;

function toolCard(id: string, name: string, status: ToolCard["status"], startedAt = 0): ToolCard {
  return { id, kind: "tool", name, status, args: "", output: "", deltas: "", startedAt };
}

function readFunctionCall(block: WireContent) {
  const raw = block.function_call;
  if (!raw || typeof raw !== "object") return null;
  const { id, name, arguments: args } = raw as Record<string, unknown>;
  return {
    id: typeof id === "string" ? id : undefined,
    name: typeof name === "string" ? name : undefined,
    args: typeof args === "string" ? args : JSON.stringify(args),
  };
}

/** Convert persisted wire messages into timeline items.
 *
 * Pairs assistant ``function_call`` blocks with the matching ``function``-role
 * result message into a single ``kind: "tool"`` card, so the saved view looks
 * the same as the live streaming view. Per-user-message mode tags are read
 * from ``chatMeta.message_modes[<index>]`` (a `{ [index]: "agent"|"plan"|"ask" }`
 * map maintained by the GUI when the user sends a message).
 */
export function wireMessagesToTimeline(
  messages: WireMessage[],
  chatMeta: Record<string, unknown> | undefined = undefined,
): TimelineItem[] {
  const messageModes = chatMeta?.message_modes as Record<string, unknown> | undefined;
  const items: TimelineItem[] = [];
  type PendingCall = { card: ToolCard; key: string };
  const byId = new Map<string, PendingCall>();
  const byName = new Map<string, Set<PendingCall>>();
  let syntheticToolOrdinal = 0;

  messages.forEach((message, i) => {
    const baseId = `message-${message.role}-${message.index}-${i}`;

    // function-role messages carry the raw tool result.
    if (message.role === "function") {
      const { name, function_call_id: callId } = message;
      const output = message.content.map((block) =>
        block.type === "function" ? String(block.function ?? "") : blockPreview(block).text,
      ).filter(Boolean).join("\n");
      // Some providers return a different ID or only a name. Consume each call once.
      const pending = (callId ? byId.get(callId) : undefined)
        ?? (name ? byName.get(name)?.values().next().value : undefined)
        ?? byId.get(`ord:${syntheticToolOrdinal - 1}`);
      const parsed = parseToolObject(output);
      const status = looksLikeToolError(output, parsed) ? "error" : "done";
      if (pending) {
        const { key, card } = pending;
        if (byId.get(key) === pending) byId.delete(key);
        const siblings = byName.get(card.name);
        siblings?.delete(pending);
        if (siblings?.size === 0) byName.delete(card.name);
        card.output = output;
        card.status = status;
        const diff = extractDiffSummary(card.name, output, parsed);
        if (diff) card.diff = diff;
      } else {
        items.push({ ...toolCard(`${baseId}-orphan`, name ?? "tool", status), output });
      }
      return;
    }

    const textParts: string[] = [];
    const attachments: string[] = [];
    const audio: AudioRef[] = [];
    let thinkingBuffer = "";

    const flushThinking = (suffix: string) => {
      if (thinkingBuffer.trim()) {
        items.push({
          id: `${baseId}-thinking-${suffix}`,
          kind: "thinking",
          content: thinkingBuffer,
        });
      }
      thinkingBuffer = "";
    };

    message.content.forEach((block, blockIdx) => {
      const ty = typeof block.type === "string" ? block.type : "";
      if (ty === "thinking") {
        const value = block.thinking;
        if (typeof value === "string") {
          thinkingBuffer += (thinkingBuffer ? "\n" : "") + value;
        }
        return;
      }
      if (ty === "function_call" || ty === "thinking_function_call") {
        flushThinking(String(blockIdx));
        const call = readFunctionCall(block);
        const name = call?.name ?? "tool";
        // An interrupted historical call is settled even when it has no result.
        const card = toolCard(`${baseId}-tool-${blockIdx}`, name, "done");
        card.args = call?.args ?? "";
        items.push(card);
        const key = call?.id ?? `ord:${syntheticToolOrdinal}`;
        const pending = { card, key };
        byId.set(key, pending);
        if (call?.name) {
          const siblings = byName.get(name);
          if (siblings) siblings.add(pending);
          else byName.set(name, new Set([pending]));
        }
        syntheticToolOrdinal += 1;
        return;
      }
      flushThinking(String(blockIdx));
      const clip = audioRefFromBlock(block);
      if (clip) {
        audio.push(clip);
        return;
      }
      const preview = blockPreview(block);
      if (preview.text) {
        textParts.push(preview.text);
      }
      if (preview.attachment) {
        attachments.push(preview.attachment);
      }
    });
    flushThinking("end");

    const text = textParts.join("\n\n");
    if (text || attachments.length > 0 || audio.length > 0) {
      const item: Extract<TimelineItem, { kind: "message" }> = {
        id: baseId,
        kind: "message",
        role: message.role,
        text,
        attachments,
      };
      if (typeof message.index === "number" && Number.isInteger(message.index)) {
        item.messageIndex = message.index;
      }
      if (audio.length > 0) {
        item.audio = audio;
      }
      if (message.role === "user") {
        const mode = messageModes?.[message.index];
        if (mode != null) item.mode = normalizeMode(mode);
      }
      items.push(item);
    }
  });
  return items;
}

export function appendStreamRow(
  items: TimelineItem[],
  row: StreamRow,
  now = Date.now(),
): TimelineItem[] {
  switch (row.type) {
    case "delta":
      return appendText(items, "assistant-live", String(row.content ?? ""));
    case "thinking":
      return appendText(items, "thinking", String(row.content ?? ""));
    case "model_info": {
      const item: Extract<TimelineItem, { kind: "model" }> = {
        id: `model-${items.length}`,
        kind: "model",
        model: String(row.model ?? ""),
      };
      if (typeof row.reason === "string" && row.reason) item.reason = row.reason;
      if (row.auto === true) item.auto = true;
      return [...items, item];
    }
    case "transcript":
      return [
        ...items,
        {
          id: `transcript-${items.length}`,
          kind: "transcript",
          text: String(row.text ?? ""),
          engine: String(row.engine ?? ""),
        },
      ];
    case "tool_call_start": {
      // The runtime guarantees one ``tool_call_start`` per call (gated on
      // ``is_new`` per (turn, index) tuple). We must NOT dedup by row.index
      // here: across turns / across user messages the index resets to 0 and
      // a stale match would silently swallow the new card. Use the current
      // items.length as a strictly-monotonic id so every start spawns a card.
      const id = `tool-${items.length}-${String(row.tool_call_id ?? row.index ?? 0)}`;
      return [...items, {
        ...toolCard(id, String(row.name || "tool"), "running", now),
        streamIndex: typeof row.index === "number" ? row.index : undefined,
        callId: String(row._id ?? row.tool_call_id ?? "") || undefined,
      }];
    }
    case "tool_call_delta":
    case "tool_call": {
      // A reconnect or a recovered call can arrive without a streaming start.
      let index = findToolIndex(items, row);
      if (index < 0) {
        index = items.length;
        items = appendStreamRow(items, { ...row, type: "tool_call_start" }, now);
      }
      const tool = items[index];
      if (tool.kind !== "tool") return items;
      const name = String(row.name || tool.name);
      const updated = row.type === "tool_call_delta"
        ? { ...tool, name, deltas: tool.deltas + String(row.delta ?? "") }
        : {
            ...tool,
            name,
            args: String(row.arguments ?? tool.args),
            callId: String(row._id ?? row.tool_call_id ?? "") || tool.callId,
          };
      return replaceItem(items, index, updated);
    }
    case "tool_result": {
      const index = findToolIndex(items, row);
      const tool = items[index];
      if (tool?.kind !== "tool") return items;
      const output = String(row.result ?? "");
      const parsed = parseToolObject(output);
      return replaceItem(items, index, {
        ...tool,
        name: String(row.name || tool.name),
        output,
        diff: extractDiffSummary(tool.name, output, parsed),
        status: looksLikeToolError(output, parsed) ? "error" : "done",
        completedAt: now,
      });
    }
    case "tool_pending": {
      // The runtime announces the call (tool_call_start / tool_call) before
      // asking for permission, so turn that running card into the pending
      // one instead of rendering the same call twice.
      const index = findToolIndex(items, row);
      const previous = items[index];
      const card = previous?.kind === "tool" ? previous : {
        ...toolCard(`pending-${String(row.decision_id ?? items.length)}`, String(row.name ?? "tool"), "pending", now),
        callId: String(row._id ?? row.tool_call_id ?? "") || undefined,
      };
      const pending: ToolCard = {
        ...card,
        status: "pending",
        args: String(row.arguments ?? "") || card.args,
        decisionId: String(row.decision_id ?? ""),
        warning: String(row.warning ?? ""),
        ...rememberFields(row),
      };
      return index < 0 ? [...items, pending] : replaceItem(items, index, pending);
    }
    case "notice": {
      const notice: TimelineItem = {
        id: `notice-${items.length}`,
        kind: "notice",
        level: String(row.level ?? "info"),
        message: String(row.message ?? ""),
        ...(row.progress ? { progress: true } : {}),
      };
      // Progress ticks during a long silent tool call («Модель пишет… 2:30»)
      // update one row instead of stacking a new row every minute.
      const last = items[items.length - 1];
      if (row.progress && last?.kind === "notice" && last.progress) {
        return [...items.slice(0, -1), { ...notice, id: last.id }];
      }
      return [...items, notice];
    }
    case "terminal_output":
      return [
        ...items,
        {
          id: `terminal-${items.length}`,
          kind: "terminal",
          sessionId: String(row.session_id ?? ""),
          chunk: String(row.chunk ?? ""),
        },
      ];
    case "done":
      return [
        ...items,
        {
          id: `done-${items.length}`,
          kind: "done",
          model: String(row.model ?? ""),
          stopReason: String(row.stop_reason ?? "completed"),
        },
      ];
    case "error":
      return [
        ...items,
        { id: `error-${items.length}`, kind: "error", message: String(row.message ?? "") },
      ];
    default:
      return items;
  }
}

/** Stream events that tell clients to discard what a cancelled request
 *  streamed (the loop re-sends a stalled request):
 *  ``{type: "retract", reason, text, thinking, tool_calls}``, sent just
 *  before the "Retrying once." notice. ``turn_restart`` is an alias. */
export const RETRACT_EVENT_TYPES: ReadonlySet<string> = new Set(["retract", "turn_restart"]);

/** What a ``retract`` event takes back: the suffixes of streamed text and
 *  thinking since the last ``tool_result``, and the number of tool cards
 *  opened (``tool_call_start``) that never got their ``tool_call``. */
export type RetractInfo = { text?: string; thinking?: string; toolCalls?: number };

export function retractFromRow(row: StreamRow): RetractInfo {
  const info: RetractInfo = {};
  if (typeof row.text === "string") info.text = row.text;
  if (typeof row.thinking === "string") info.thinking = row.thinking;
  const calls = Number(row.tool_calls);
  if (row.tool_calls !== undefined && row.tool_calls !== null && Number.isFinite(calls)) {
    info.toolCalls = Math.max(0, Math.floor(calls));
  }
  return info;
}

/**
 * Take back what a cancelled request streamed. Only the part after the last
 * finished tool (one with its ``tool_result``) is touched: the ``text`` /
 * ``thinking`` suffixes are trimmed from the trailing reply / thinking
 * bubbles (across several when they were split), and the last
 * ``toolCalls`` unfinished tool cards are dropped. Completed tool calls and
 * results are never removed. Without any detail (a bare ``turn_restart``)
 * the whole partial turn goes (``dropPartialTurn``). Returns ``items``
 * itself when nothing changes.
 */
export function applyRetract(items: TimelineItem[], info: RetractInfo): TimelineItem[] {
  if (info.text === undefined && info.thinking === undefined && info.toolCalls === undefined) {
    return dropPartialTurn(items);
  }
  let start = 0;
  for (let i = items.length - 1; i >= 0; i -= 1) {
    const item = items[i]!;
    if (item.kind === "tool" && (item.status === "done" || item.status === "error")) {
      start = i + 1;
      break;
    }
  }
  const out = items.slice();
  let changed = false;
  const trim = (kind: "assistant-live" | "thinking", count: number) => {
    let left = count;
    for (let i = out.length - 1; i >= start && left > 0; i -= 1) {
      const item = out[i]!;
      if (item.kind !== kind) continue;
      if (item.content.length <= left) {
        left -= item.content.length;
        out.splice(i, 1);
      } else {
        out[i] = { ...item, content: item.content.slice(0, item.content.length - left) };
        left = 0;
      }
      changed = true;
    }
  };
  trim("assistant-live", info.text?.length ?? 0);
  trim("thinking", info.thinking?.length ?? 0);
  let unfinished = info.toolCalls ?? 0;
  for (let i = out.length - 1; i >= start && unfinished > 0; i -= 1) {
    const item = out[i]!;
    if (item.kind === "tool" && item.status === "running" && !item.args) {
      out.splice(i, 1);
      unfinished -= 1;
      changed = true;
    }
  }
  return changed ? out : items;
}

/**
 * Drop the current turn's partial output: streamed text and thinking, and
 * tool cards that never got their complete call, after the last settled
 * point (a finished or pending tool, a message, model/transcript rows).
 * Notices and errors stay. Returns ``items`` itself when nothing changes.
 */
export function dropPartialTurn(items: TimelineItem[]): TimelineItem[] {
  let start = items.length;
  while (start > 0) {
    const item = items[start - 1]!;
    const partial =
      item.kind === "assistant-live" ||
      item.kind === "thinking" ||
      item.kind === "notice" ||
      item.kind === "error" ||
      (item.kind === "tool" && item.status === "running" && !item.args);
    if (!partial) break;
    start -= 1;
  }
  const tail = items.slice(start);
  const kept = tail.filter(
    (item) =>
      item.kind !== "assistant-live" &&
      item.kind !== "thinking" &&
      !(item.kind === "tool" && item.status === "running" && !item.args),
  );
  return kept.length === tail.length ? items : [...items.slice(0, start), ...kept];
}

export function pendingToolFromItem(item: TimelineItem): PendingTool | null {
  if (item.kind !== "tool" || item.status !== "pending" || !item.decisionId) {
    return null;
  }
  return {
    decision_id: item.decisionId,
    name: item.name,
    arguments: item.args,
    remember_supported: item.rememberSupported ?? false,
    remember_pattern: item.rememberPattern ?? null,
    warning: item.warning ?? "",
  };
}

function rememberFields(row: StreamRow): { rememberSupported: boolean; rememberPattern: string | null } {
  const pattern = typeof row.remember_pattern === "string" ? row.remember_pattern.trim() : "";
  return { rememberSupported: row.remember_supported === true, rememberPattern: pattern || null };
}

function appendText(
  items: TimelineItem[],
  kind: "assistant-live" | "thinking",
  content: string,
): TimelineItem[] {
  if (!content) {
    return items;
  }
  const last = items.at(-1);
  if (last?.kind === kind) {
    return replaceItem(items, items.length - 1, { ...last, content: last.content + content });
  }
  return [...items, { id: `${kind}-${items.length}`, kind, content }];
}

function replaceItem(items: TimelineItem[], index: number, item: TimelineItem): TimelineItem[] {
  const next = items.slice();
  next[index] = item;
  return next;
}

function findToolIndex(items: TimelineItem[], row: StreamRow): number {
  const name = String(row.name ?? "");
  const callId = String(row._id ?? row.tool_call_id ?? "");
  if (callId) {
    const exact = items.findIndex((item) => item.kind === "tool" && item.callId === callId);
    if (exact >= 0) return exact;
  }
  const final = row.type === "tool_call";
  const writing = final || row.type === "tool_call_delta";
  function matches(item: TimelineItem): boolean {
    if (item.kind !== "tool" || item.status !== "running" || (callId && item.callId)) return false;
    if (writing) {
      if (item.args) return false;
      // The stream index remains stable while the tool name arrives in fragments.
      if (row.index !== undefined && item.streamIndex !== undefined) return row.index === item.streamIndex;
    }
    return !name || item.name === name || item.name === "tool";
  }
  // Finals without an index arrive in call order. Other events prefer the latest open card.
  if (final) return items.findIndex(matches);
  for (let i = items.length - 1; i >= 0; i--) {
    if (matches(items[i]!)) return i;
  }
  return -1;
}
