/**
 * Follow one chat's run over ``GET /chats/{id}/events?after=<seq>``.
 *
 * - Connects with ``after = store.lastSeq(chatId)``; every applied event
 *   advances the cursor, so a reconnect after a dropped connection resumes
 *   exactly where it stopped (and the store drops any replayed duplicates).
 * - Reconnects with exponential backoff while the run is live.
 * - On ``run_end`` (or ``idle`` while we still show a live run) reloads
 *   ``GET /chats/{id}`` and settles the run, then returns. The caller wakes
 *   a new subscription when the next run starts.
 */
import type { WireChat } from "./api";
import { reconnectDelay, type ChatRunState } from "./runState";
import type { RunStore } from "./runStore";
import type { RunEvent, SessionsApi } from "./sessionsApi";

export type FollowResult = "settled" | "aborted" | "gave_up";

export type FollowOptions = {
  api: Pick<SessionsApi, "events" | "loadChat">;
  store: RunStore;
  chatId: string;
  signal: AbortSignal;
  onEvent?: (chatId: string, ev: RunEvent) => void;
  onSettled?: (chatId: string, chat: WireChat | null, run: ChatRunState) => void;
  /** The server reported nothing running and nothing new for this chat. */
  onIdle?: (chatId: string) => void;
  /** Injected for tests. */
  sleep?: (ms: number, signal: AbortSignal) => Promise<void>;
  /** Give up after this many consecutive failed connects (default: never). */
  maxAttempts?: number;
};

export function abortableSleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) {
      resolve();
      return;
    }
    const handle = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(handle);
      resolve();
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

export async function followChat(opts: FollowOptions): Promise<FollowResult> {
  const { api, store, chatId, signal } = opts;
  const sleep = opts.sleep ?? abortableSleep;
  const maxAttempts = opts.maxAttempts ?? Number.POSITIVE_INFINITY;
  let failures = 0;

  store.setConnection(chatId, "connecting");
  try {
    while (!signal.aborted) {
      const after = store.lastSeq(chatId);
      let outcome: "run_end" | "idle" | "dropped" = "dropped";
      try {
        for await (const ev of api.events(chatId, after, signal)) {
          if (signal.aborted) return "aborted";
          failures = 0;
          store.setConnection(chatId, "live");
          store.applyEvent(chatId, ev);
          opts.onEvent?.(chatId, ev);
          if (ev.type === "run_end") {
            outcome = "run_end";
            break;
          }
          if (ev.type === "idle") {
            outcome = "idle";
            break;
          }
        }
      } catch {
        if (signal.aborted) return "aborted";
        outcome = "dropped";
      }
      if (signal.aborted) return "aborted";

      if (outcome !== "dropped") {
        const run = store.getRun(chatId);
        if (outcome === "idle" && run.settled) {
          // Nothing running and nothing new: the view already shows the
          // persisted chat.
          opts.onIdle?.(chatId);
          return "settled";
        }
        const token = store.beginLoad(chatId);
        let chat: WireChat | null = null;
        try {
          chat = await api.loadChat(chatId);
        } catch {
          chat = null;
        }
        if (signal.aborted) return "aborted";
        store.settle(chatId, chat, token);
        opts.onSettled?.(chatId, chat, store.getRun(chatId));
        return "settled";
      }

      failures += 1;
      if (failures >= maxAttempts) return "gave_up";
      store.setConnection(chatId, "reconnecting");
      await sleep(reconnectDelay(failures - 1), signal);
    }
    return "aborted";
  } finally {
    if (!signal.aborted) store.setConnection(chatId, "idle");
  }
}
