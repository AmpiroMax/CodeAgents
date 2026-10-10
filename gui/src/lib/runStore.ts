/**
 * Per-chat state container for live runs and persisted chats.
 *
 * Everything is keyed by chat id: an event or a late ``GET /chats/{id}``
 * response for chat A can only ever touch A's slot, so navigating to chat B
 * while A is streaming never leaks A's output into B's view.
 *
 * Mutations are synchronous (the subscription loop needs the fresh
 * ``lastSeq`` immediately on reconnect); React is notified through
 * ``subscribe``/``getVersion`` (``useSyncExternalStore``) at most once per
 * animation frame so token-rate deltas don't re-render the timeline on
 * every row.
 */
import type { WireChat } from "./api";
import {
  applyRunEvent,
  initialRunState,
  resolvePendingItems,
  settleRun,
  type ChatRunState,
} from "./runState";
import type { RunEvent } from "./sessionsApi";

export type ConnectionState = "idle" | "connecting" | "live" | "reconnecting";

type Schedule = (fn: () => void) => void;

const defaultSchedule: Schedule = (fn) => {
  if (typeof requestAnimationFrame === "function" && typeof document !== "undefined" && !document.hidden) {
    requestAnimationFrame(() => fn());
  } else {
    setTimeout(fn, 16);
  }
};

export class RunStore {
  private runs = new Map<string, ChatRunState>();
  private chats = new Map<string, WireChat>();
  private chatErrors = new Map<string, string>();
  private loadTokens = new Map<string, { issued: number; applied: number }>();
  private connections = new Map<string, ConnectionState>();
  private listeners = new Set<() => void>();
  private version = 0;
  private scheduled = false;
  private readonly schedule: Schedule;

  constructor(schedule: Schedule = defaultSchedule) {
    this.schedule = schedule;
  }

  // ── reads ──────────────────────────────────────────────────────────
  getRun(chatId: string): ChatRunState {
    return this.runs.get(chatId) ?? initialRunState(chatId);
  }

  hasRun(chatId: string): boolean {
    return this.runs.has(chatId);
  }

  lastSeq(chatId: string): number {
    return this.runs.get(chatId)?.lastSeq ?? 0;
  }

  getChat(chatId: string): WireChat | null {
    return this.chats.get(chatId) ?? null;
  }

  getChatError(chatId: string): string | null {
    return this.chatErrors.get(chatId) ?? null;
  }

  getConnection(chatId: string): ConnectionState {
    return this.connections.get(chatId) ?? "idle";
  }

  // ── writes ─────────────────────────────────────────────────────────
  /** Apply one stream event to ``chatId``. Returns false for duplicates. */
  applyEvent(chatId: string, ev: RunEvent, now = Date.now()): boolean {
    const prev = this.getRun(chatId);
    const next = applyRunEvent(prev, ev, now);
    if (next === prev) return false;
    this.runs.set(chatId, next);
    this.emit();
    return true;
  }

  /** Reserve a token before ``GET /chats/{id}`` so an older response can
   *  never overwrite a newer one. */
  beginLoad(chatId: string): number {
    const t = this.loadTokens.get(chatId) ?? { issued: 0, applied: 0 };
    t.issued += 1;
    this.loadTokens.set(chatId, t);
    return t.issued;
  }

  /** Store a loaded chat; ignored when a newer load already landed. */
  setChat(chatId: string, chat: WireChat, token?: number): boolean {
    const t = this.loadTokens.get(chatId) ?? { issued: 0, applied: 0 };
    const tok = token ?? t.issued + 1;
    if (tok < t.applied) return false;
    t.applied = tok;
    t.issued = Math.max(t.issued, tok);
    this.loadTokens.set(chatId, t);
    this.chats.set(chatId, chat);
    this.chatErrors.delete(chatId);
    this.emit();
    return true;
  }

  setChatError(chatId: string, message: string): void {
    this.chatErrors.set(chatId, message);
    this.emit();
  }

  /** Persisted history reloaded after ``run_end``/``idle``: swap the live
   *  items for it in one notification. */
  settle(chatId: string, chat: WireChat | null, token?: number): void {
    // If a newer snapshot is already shown, setChat ignores this one; the
    // run is settled either way.
    if (chat) this.setChat(chatId, chat, token);
    this.runs.set(chatId, settleRun(this.getRun(chatId)));
    this.emit();
  }

  /** Drop the stream cursor: the next connect (``after=0``) asks for the
   *  current or most recent run instead of resuming where we were. */
  resetCursor(chatId: string): void {
    const run = this.runs.get(chatId);
    if (!run || run.lastSeq === 0) return;
    this.runs.set(chatId, { ...run, lastSeq: 0 });
    this.emit();
  }

  /** Optimistically close the permission prompt after the user answered. */
  resolvePending(chatId: string, decisionId: string, approved: boolean): void {
    const run = this.runs.get(chatId);
    if (!run) return;
    const items = resolvePendingItems(run.items, decisionId, approved);
    if (items === run.items) return;
    this.runs.set(chatId, { ...run, items });
    this.emit();
  }

  setConnection(chatId: string, state: ConnectionState): void {
    if (this.connections.get(chatId) === state) return;
    this.connections.set(chatId, state);
    this.emit();
  }

  forget(chatId: string): void {
    this.runs.delete(chatId);
    this.chats.delete(chatId);
    this.chatErrors.delete(chatId);
    this.loadTokens.delete(chatId);
    this.connections.delete(chatId);
    this.emit();
  }

  // ── useSyncExternalStore plumbing ──────────────────────────────────
  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  getVersion = (): number => this.version;

  private emit(): void {
    this.version += 1;
    if (this.scheduled) return;
    this.scheduled = true;
    this.schedule(() => {
      this.scheduled = false;
      for (const l of Array.from(this.listeners)) l();
    });
  }
}
