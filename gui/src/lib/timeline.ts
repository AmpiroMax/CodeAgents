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

export type DiffSummary = {
  title: string;
  added: number;
  removed: number;
  preview: string[];
  /** ``pending_edit_id`` of an ``edit_file`` result: the card can be accepted/rejected. */
  editId?: string;
  /** The edited file, when the tool reported it. */
  path?: string;
};

export const FILE_WRITE_TOOLS = new Set(["write_file", "edit_file", "create_file"]);

export function fileWriteResult(name: string, output: string): { path?: string; needsTarget?: boolean } | null {
  if (!FILE_WRITE_TOOLS.has(name) || !output.trim()) return null;
  try {
    const result = JSON.parse(output) as Record<string, unknown> | null;
    if (result?.status === "target_selection_required") return { needsTarget: true };
    if (typeof result?.resolved_path === "string") return { path: result.resolved_path };
    if (typeof result?.path === "string" && ["created", "overwritten", "edited"].includes(String(result.status))) {
      return { path: result.path };
    }
  } catch {
    const diff = toolJsonDiff(output);
    if (diff?.path) return { path: diff.path };
  }
  return null;
}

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
  if (
    ty === "thinking" &&
    typeof (block as { thinking?: string }).thinking === "string"
  ) {
    return { text: (block as { thinking: string }).thinking };
  }
  if (ty === "image" && typeof (block as { image?: string }).image === "string") {
    const src = (block as { image: string }).image;
    return { text: "", attachment: `image: ${src}` };
  }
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
      text: JSON.stringify((block as { function_call?: unknown }).function_call ?? {}),
    };
  }
  return { text: `[${ty || "content"}]` };
}

type FunctionCallBlock = {
  id?: string;
  name?: string;
  arguments?: unknown;
};

function readFunctionCall(block: WireContent): FunctionCallBlock | null {
  const fc = (block as { function_call?: unknown }).function_call;
  if (!fc || typeof fc !== "object") {
    return null;
  }
  const obj = fc as Record<string, unknown>;
  const args = obj.arguments;
  return {
    id: typeof obj.id === "string" ? obj.id : undefined,
    name: typeof obj.name === "string" ? obj.name : undefined,
    arguments:
      typeof args === "string"
        ? args
        : args !== undefined
          ? JSON.stringify(args)
          : undefined,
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
  const messageModes =
    chatMeta && typeof chatMeta === "object"
      ? ((chatMeta as Record<string, unknown>).message_modes as
          | Record<string, unknown>
          | undefined)
      : undefined;
  const modeFor = (index: number): string | undefined => {
    if (!messageModes) {
      return undefined;
    }
    const raw = messageModes[String(index)];
    return raw == null ? undefined : normalizeMode(raw);
  };

  const items: TimelineItem[] = [];
  // Map from function_call id (or synthetic ordinal) → tool item index inside
  // ``items``. Used to attach the function-role result later.
  const pendingToolIndex = new Map<string, number>();
  let syntheticToolOrdinal = 0;

  messages.forEach((message, i) => {
    const baseId = `message-${message.role}-${message.index}-${i}`;

    // function-role messages carry the raw tool result.
    if (message.role === "function") {
      const fnName = (message as unknown as { name?: string }).name;
      const callId = (message as unknown as { function_call_id?: string })
        .function_call_id;
      const text = message.content
        .map((block) => {
          const ty = typeof block.type === "string" ? block.type : "";
          if (ty === "function") {
            return String((block as { function?: string }).function ?? "");
          }
          return blockPreview(block).text;
        })
        .filter(Boolean)
        .join("\n");
      // Try every key we might have keyed the call under, in priority order.
      // Real-world chats: providers often disagree on call-id schemes
      // (assistant uses one, function-role result uses another like
      // ``call_0_0``), so we always fall back to a name match and finally to
      // the most recent un-paired tool of any name.
      const candidates: string[] = [];
      if (callId) candidates.push(callId);
      if (fnName) candidates.push(`name:${fnName}`);
      candidates.push(`ord:${syntheticToolOrdinal - 1}`);
      let slot: number | undefined;
      for (const k of candidates) {
        const v = pendingToolIndex.get(k);
        if (v !== undefined) {
          slot = v;
          break;
        }
      }
      if (slot !== undefined) {
        const tool = items[slot];
        if (tool && tool.kind === "tool") {
          const diff = extractDiffSummary(tool.name, text);
          items[slot] = {
            ...tool,
            output: text,
            status: looksLikeToolError(text) ? "error" : "done",
            ...(diff ? { diff } : {}),
          };
        }
        // Also clear sibling keys pointing at the same slot so a later
        // function-role doesn't accidentally re-bind to the same call.
        for (const [k, v] of pendingToolIndex) {
          if (v === slot) pendingToolIndex.delete(k);
        }
      } else {
        items.push({
          id: `${baseId}-orphan`,
          kind: "tool",
          name: fnName ?? "tool",
          status: looksLikeToolError(text) ? "error" : "done",
          args: "",
          output: text,
          deltas: "",
          startedAt: 0,
        });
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
        const value = (block as { thinking?: string }).thinking;
        if (typeof value === "string") {
          thinkingBuffer += (thinkingBuffer ? "\n" : "") + value;
        }
        return;
      }
      if (ty === "function_call" || ty === "thinking_function_call") {
        flushThinking(String(blockIdx));
        const call = readFunctionCall(block);
        const name = call?.name ?? "tool";
        const args =
          typeof call?.arguments === "string" ? call.arguments : "";
        const key = call?.id ?? `ord:${syntheticToolOrdinal}`;
        const id = `${baseId}-tool-${blockIdx}`;
        // Persisted view starts from "done" — if a result actually exists in
        // the chat we'll attach it below; if it doesn't (orphaned call from a
        // previous interrupted run) we still show a settled card instead of a
        // never-ending "running" indicator.
        items.push({
          id,
          kind: "tool",
          name,
          status: "done",
          args,
          output: "",
          deltas: "",
          startedAt: 0,
        });
        pendingToolIndex.set(key, items.length - 1);
        if (call?.name) {
          // Also key by name to handle providers that drop the call id.
          const nameKey = `name:${call.name}`;
          if (!pendingToolIndex.has(nameKey)) {
            pendingToolIndex.set(nameKey, items.length - 1);
          }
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
        const mode = modeFor(message.index);
        if (mode) {
          item.mode = mode;
        }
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
      return [
        ...items,
        {
          id,
          kind: "tool",
          streamIndex: typeof row.index === "number" ? row.index : undefined,
          callId: String(row._id ?? row.tool_call_id ?? "") || undefined,
          name: String(row.name || "tool"),
          status: "running",
          args: "",
          output: "",
          deltas: "",
          startedAt: now,
        },
      ];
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
    case "tool_result":
      return updateLastTool(items, row, (tool) => {
        const output = String(row.result ?? "");
        return {
          ...tool,
          name: String(row.name || tool.name),
          output,
          diff: extractDiffSummary(tool.name, output),
          status: looksLikeToolError(output) ? "error" : "done",
          completedAt: now,
        };
      });
    case "tool_pending": {
      // The runtime announces the call (tool_call_start / tool_call) before
      // asking for permission, so turn that running card into the pending
      // one instead of rendering the same call twice.
      const index = findToolIndex(items, row);
      if (index >= 0) {
        const tool = items[index];
        if (tool && tool.kind === "tool") {
          const merged: TimelineItem = {
            ...tool,
            status: "pending",
            args: String(row.arguments ?? "") || tool.args,
            decisionId: String(row.decision_id ?? ""),
            warning: String(row.warning ?? ""),
            ...rememberFields(row),
          };
          return replaceItem(items, index, merged);
        }
      }
      return [
        ...items,
        {
          id: `pending-${String(row.decision_id ?? items.length)}`,
          callId: String(row._id ?? row.tool_call_id ?? "") || undefined,
          kind: "tool",
          name: String(row.name ?? "tool"),
          status: "pending",
          args: String(row.arguments ?? ""),
          output: "",
          deltas: "",
          startedAt: now,
          decisionId: String(row.decision_id ?? ""),
          warning: String(row.warning ?? ""),
          ...rememberFields(row),
        },
      ];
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

export type FirstToolTiming = {
  first_tool_seconds?: number;
  first_tool_event_only?: true;
};

export function firstToolTiming(row: Record<string, unknown>): FirstToolTiming {
  const seconds = row.first_tool_seconds;
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) return {};
  return {
    first_tool_seconds: seconds,
    ...(row.first_tool_event_only === true && { first_tool_event_only: true as const }),
  };
}

export type ContextUsageRow = FirstToolTiming & {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  context_window: number;
  estimated?: boolean;
  /** Decode speed of the model call (tok/s), when known. */
  tokens_per_second?: number;
  first_token_seconds?: number;
  /** Prompt prefill speed (tok/s), when the runtime reports it. */
  prompt_tokens_per_second?: number;
  prompt_processed_tokens?: number;
  cached_prompt_tokens?: number;
  prefill_seconds?: number;
  model_load_seconds?: number;
  first_text_seconds?: number;
  request_seconds?: number;
  context_fit_seconds?: number;
  model_prepare_seconds?: number;
  prompt_breakdown?: Record<string, number>;
  prompt_change?: Record<string, number>;
  tool_schema_names?: string[];
};

export const TOOL_SCHEMA_NAME_LIMIT = 32;

export function toolSchemaNames(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const names = value.slice(0, TOOL_SCHEMA_NAME_LIMIT).filter((n): n is string =>
    typeof n === "string" && n.length > 0 && n.length <= 128);
  return names.length ? names : undefined;
}

function positiveOrNull(value: unknown): number | null {
  if (value === null || value === undefined || value === "") return null;
  const n = Number(value);
  return Number.isFinite(n) && n > 0 ? n : null;
}

export function tokenCounts(value: unknown): Record<string, number> | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const counts: Record<string, number> = {};
  for (const [key, raw] of Object.entries(value)) {
    if (typeof raw === "number" && Number.isSafeInteger(raw) && raw >= 0) counts[key] = raw;
  }
  return counts;
}

/** Extract a ``context_usage`` row into a typed object, or ``null`` if it isn't one. */
export function contextUsageFromRow(row: StreamRow): ContextUsageRow | null {
  return row.type === "context_usage" ? readContextUsage(row) : null;
}

/** Persisted usage has the same fields as the stream, without the event type. */
export function usageFromMeta(raw: unknown): ContextUsageRow | null {
  return raw && typeof raw === "object" ? readContextUsage({ ...raw }) : null;
}

export function readContextUsage(row: Record<string, unknown>): ContextUsageRow {
  const usage: ContextUsageRow = {
    ...firstToolTiming(row),
    prompt_tokens: Number(row.prompt_tokens ?? 0) || 0,
    completion_tokens: Number(row.completion_tokens ?? 0) || 0,
    total_tokens: Number(row.total_tokens ?? 0) || 0,
    context_window: Number(row.context_window ?? 0) || 0,
  };
  if (row.estimated === true) usage.estimated = true;
  const names = toolSchemaNames(row.tool_schema_names);
  if (names) usage.tool_schema_names = names;
  if (typeof row.first_token_seconds === "number" && row.first_token_seconds >= 0) {
    usage.first_token_seconds = row.first_token_seconds;
  }
  const tps = positiveOrNull(row.tokens_per_second);
  if (tps !== null) usage.tokens_per_second = tps;
  const prefill = positiveOrNull(row.prompt_tokens_per_second);
  if (prefill !== null) usage.prompt_tokens_per_second = prefill;
  for (const field of [
    "prompt_processed_tokens", "cached_prompt_tokens", "prefill_seconds",
    "model_load_seconds", "first_text_seconds", "request_seconds",
    "context_fit_seconds", "model_prepare_seconds",
  ] as const) {
    const value = row[field];
    if (typeof value === "number" && Number.isFinite(value) && value >= 0) usage[field] = value;
  }
  for (const field of ["prompt_breakdown", "prompt_change"] as const) {
    const counts = tokenCounts(row[field]);
    if (counts) usage[field] = counts;
  }
  return usage;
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
    return [
      ...items.slice(0, -1),
      { ...last, content: last.content + content },
    ] as TimelineItem[];
  }
  return [...items, { id: `${kind}-${items.length}`, kind, content }];
}

function replaceItem(items: TimelineItem[], index: number, item: TimelineItem): TimelineItem[] {
  const next = items.slice();
  next[index] = item;
  return next;
}

function updateLastTool(
  items: TimelineItem[],
  row: StreamRow,
  update: (tool: Extract<TimelineItem, { kind: "tool" }>) => TimelineItem,
): TimelineItem[] {
  const index = findToolIndex(items, row);
  if (index < 0) {
    return items;
  }
  const tool = items[index];
  if (!tool || tool.kind !== "tool") {
    return items;
  }
  return replaceItem(items, index, update(tool));
}

function findToolIndex(items: TimelineItem[], row: StreamRow): number {
  const name = String(row.name ?? "");
  const callId = String(row._id ?? row.tool_call_id ?? "");
  if (callId) {
    const exact = items.findIndex((item) => item.kind === "tool" && item.callId === callId);
    if (exact >= 0) return exact;
  }
  if (row.type === "tool_call") {
    // Finals without an index are emitted in call order.
    return items.findIndex((item) => {
      if (item.kind !== "tool" || item.status !== "running" || item.args) return false;
      if (callId && item.callId && item.callId !== callId) return false;
      if (row.index !== undefined && item.streamIndex !== undefined) return item.streamIndex === row.index;
      return !name || item.name === name || item.name === "tool";
    });
  }
  for (let i = items.length - 1; i >= 0; i -= 1) {
    const item = items[i];
    if (item?.kind === "tool" && item.status === "running") {
      if (callId && item.callId) continue;
      if (row.type === "tool_call_delta") {
        if (item.args) continue;
        if (row.index !== undefined && item.streamIndex !== undefined) {
          // A stream index stays stable even while the name is arriving.
          if (item.streamIndex === row.index) return i;
          continue;
        }
      }
      if (!name || item.name === name || item.name === "tool") {
        return i;
      }
    }
  }
  return -1;
}

/** Best-effort detection of failed tool results.
 *
 * Backends (and the agent's own argument validator) return errors as a JSON
 * blob with ``error`` / ``status: "rejected_*"`` / ``status: "error"`` keys.
 * Some shell tools instead surface a plain "exit_code: 7" line. We use a
 * permissive parse so the timeline can paint a red ✕ icon instead of a
 * misleading green ✓ when the call clearly didn't succeed. */
export function looksLikeToolError(output: string): boolean {
  const text = (output || "").trim();
  if (!text) return false;
  try {
    const parsed = JSON.parse(text) as unknown;
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      const obj = parsed as Record<string, unknown>;
      if (typeof obj.error === "string" && obj.error.length > 0) return true;
      const status = typeof obj.status === "string" ? obj.status : "";
      if (
        status === "error" ||
        status === "failed" ||
        status.startsWith("rejected") ||
        status.startsWith("error")
      ) {
        return true;
      }
    }
  } catch {
    // Not JSON — fall through to heuristic checks on the raw text.
  }
  return false;
}

/** Compact one-line argument summary for tool cards (OpenCode-style).
 *
 * Tries to JSON-parse ``args``; falls back to the first 80 chars of the raw
 * string. Picks a sensible field for common tool names (path/command/query).
 */
export function summarizeToolArgs(name: string, args: string): string {
  const raw = (args || "").trim();
  if (!raw) {
    return "";
  }
  let parsed: Record<string, unknown> | null = null;
  try {
    const value = JSON.parse(raw) as unknown;
    if (value && typeof value === "object" && !Array.isArray(value)) {
      parsed = value as Record<string, unknown>;
    }
  } catch {
    parsed = null;
  }
  if (!parsed) {
    return raw.replace(/\s+/g, " ").slice(0, 120);
  }
  const preferred = [
    "command",
    "cmd",
    "path",
    "file",
    "filename",
    "query",
    "pattern",
    "url",
  ];
  for (const key of preferred) {
    const value = parsed[key];
    if (typeof value === "string" && value.trim()) {
      return value.trim().slice(0, 160);
    }
  }
  const first = Object.entries(parsed)[0];
  if (first) {
    const [key, value] = first;
    const text = typeof value === "string" ? value : JSON.stringify(value);
    return `${key}: ${text}`.slice(0, 160);
  }
  return name;
}

/** A JSON string literal's body (possibly cut off by truncation) → text. */
function decodeJsonStringBody(body: string): string {
  // Drop a dangling escape left by a cut, e.g. ``…\`` or ``…\u12``.
  const safe = body.replace(/\\(u[0-9a-fA-F]{0,3})?$/, "");
  try {
    return JSON.parse(`"${safe}"`) as string;
  } catch {
    return safe.replace(/\\n/g, "\n").replace(/\\"/g, '"').replace(/\\\\/g, "\\");
  }
}

/**
 * ``edit_file`` results are JSON (``{"status", "path", "pending_edit_id",
 * "diff", …}``), so the diff's newlines are escaped. Read the fields out —
 * also from a result truncated in the middle (then not valid JSON).
 */
export function toolJsonDiff(
  output: string,
): { diff: string; editId?: string; path?: string } | null {
  const text = output.trimStart();
  if (!text.startsWith("{") || !text.includes('"diff"')) return null;
  try {
    const parsed = JSON.parse(text) as Record<string, unknown>;
    if (parsed && typeof parsed === "object" && typeof parsed.diff === "string") {
      const path = typeof parsed.resolved_path === "string" ? parsed.resolved_path : parsed.path;
      return {
        diff: parsed.diff,
        ...(typeof parsed.pending_edit_id === "string" ? { editId: parsed.pending_edit_id } : {}),
        ...(typeof path === "string" ? { path } : {}),
      };
    }
    return null;
  } catch {
    const diff = /"diff":\s*"((?:[^"\\]|\\.)*)/.exec(text);
    if (!diff) return null;
    const id = /"pending_edit_id":\s*"([0-9a-f]{8,32})"/.exec(text);
    const head = text.slice(0, diff.index);
    const path = /"resolved_path":\s*"((?:[^"\\]|\\.)*)"/.exec(head)
      ?? /"path":\s*"((?:[^"\\]|\\.)*)"/.exec(head);
    return {
      diff: decodeJsonStringBody(diff[1] ?? ""),
      ...(id ? { editId: id[1] } : {}),
      ...(path ? { path: decodeJsonStringBody(path[1] ?? "") } : {}),
    };
  }
}

export function extractDiffSummary(name: string, output: string): DiffSummary | undefined {
  const fromJson = toolJsonDiff(output);
  const text = fromJson ? fromJson.diff : output;
  const lower = `${name} ${text.slice(0, 200)}`.toLowerCase();
  if (
    !lower.includes("diff") &&
    !lower.includes("patch") &&
    !lower.includes("edit") &&
    !/^\s*(---|\+\+\+|@@)/m.test(text)
  ) {
    return undefined;
  }
  const lines = text.split(/\r?\n/);
  const diffLines = lines.filter((line) => /^(---|\+\+\+|@@|[-+][^-+])/.test(line));
  if (diffLines.length === 0) {
    return undefined;
  }
  return {
    title: name,
    added: diffLines.filter((line) => line.startsWith("+") && !line.startsWith("+++")).length,
    removed: diffLines.filter((line) => line.startsWith("-") && !line.startsWith("---")).length,
    preview: diffLines.slice(0, 80),
    ...(fromJson?.editId ? { editId: fromJson.editId } : {}),
    ...(fromJson?.path ? { path: fromJson.path } : {}),
  };
}
