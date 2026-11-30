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

type ChatSlot = {
  run?: ChatRunState;
  chat?: WireChat;
  error?: string;
  connection?: ConnectionState;
  issued: number;
  applied: number;
};

export class RunStore {
  private slots = new Map<string, ChatSlot>();
  private listeners = new Set<() => void>();
  private version = 0;
  private scheduled = false;
  private readonly schedule: Schedule;

  constructor(schedule: Schedule = defaultSchedule) {
    this.schedule = schedule;
  }

  private slot(chatId: string): ChatSlot {
    let slot = this.slots.get(chatId);
    if (!slot) {
      slot = { issued: 0, applied: 0 };
      this.slots.set(chatId, slot);
    }
    return slot;
  }

  // ── reads ──────────────────────────────────────────────────────────
  getRun(chatId: string): ChatRunState {
    return this.slots.get(chatId)?.run ?? initialRunState(chatId);
  }

  hasRun(chatId: string): boolean {
    return this.slots.get(chatId)?.run !== undefined;
  }

  lastSeq(chatId: string): number {
    return this.slots.get(chatId)?.run?.lastSeq ?? 0;
  }

  getChat(chatId: string): WireChat | null {
    return this.slots.get(chatId)?.chat ?? null;
  }

  getChatError(chatId: string): string | null {
    return this.slots.get(chatId)?.error ?? null;
  }

  getConnection(chatId: string): ConnectionState {
    return this.slots.get(chatId)?.connection ?? "idle";
  }

  // ── writes ─────────────────────────────────────────────────────────
  /** Apply one stream event to ``chatId``. Returns false for duplicates. */
  applyEvent(chatId: string, ev: RunEvent, now = Date.now()): boolean {
    const slot = this.slots.get(chatId);
    const prev = slot?.run ?? initialRunState(chatId);
    const next = applyRunEvent(prev, ev, now);
    if (next === prev) return false;
    (slot ?? this.slot(chatId)).run = next;
    this.emit();
    return true;
  }

  /** Reserve a token before ``GET /chats/{id}`` so an older response can
   *  never overwrite a newer one. */
  beginLoad(chatId: string): number {
    return ++this.slot(chatId).issued;
  }

  /** Store a loaded chat; ignored when a newer load already landed. */
  setChat(chatId: string, chat: WireChat, token?: number): boolean {
    const slot = this.slot(chatId);
    const tok = token ?? slot.issued + 1;
    if (tok < slot.applied) return false;
    slot.applied = tok;
    slot.issued = Math.max(slot.issued, tok);
    slot.chat = chat;
    slot.error = undefined;
    this.emit();
    return true;
  }

  setChatError(chatId: string, message: string): void {
    this.slot(chatId).error = message;
    this.emit();
  }

  /** Persisted history reloaded after ``run_end``/``idle``: swap the live
   *  items for it in one notification. */
  settle(chatId: string, chat: WireChat | null, token?: number): void {
    // If a newer snapshot is already shown, setChat ignores this one; the
    // run is settled either way.
    if (chat) this.setChat(chatId, chat, token);
    this.slot(chatId).run = settleRun(this.getRun(chatId));
    this.emit();
  }

  /** Drop the stream cursor: the next connect (``after=0``) asks for the
   *  current or most recent run instead of resuming where we were. */
  resetCursor(chatId: string): void {
    const run = this.slots.get(chatId)?.run;
    if (!run || run.lastSeq === 0) return;
    this.slot(chatId).run = { ...run, lastSeq: 0 };
    this.emit();
  }

  /** Optimistically close the permission prompt after the user answered. */
  resolvePending(chatId: string, decisionId: string, approved: boolean): void {
    const run = this.slots.get(chatId)?.run;
    if (!run) return;
    const items = resolvePendingItems(run.items, decisionId, approved);
    if (items === run.items) return;
    this.slot(chatId).run = { ...run, items };
    this.emit();
  }

  setConnection(chatId: string, state: ConnectionState): void {
    if (this.slots.get(chatId)?.connection === state) return;
    this.slot(chatId).connection = state;
    this.emit();
  }

  forget(chatId: string): void {
    this.slots.delete(chatId);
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
