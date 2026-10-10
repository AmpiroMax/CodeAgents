import { useCallback, useEffect, useRef, useSyncExternalStore } from "react";
import type { WireChat } from "../lib/api";
import { followChat } from "../lib/chatSubscription";
import type { ChatRunState } from "../lib/runState";
import type { ConnectionState, RunStore } from "../lib/runStore";
import { isChatNotFound, type RunEvent, type SessionsApi } from "../lib/sessionsApi";

export type SessionStreamHandlers = {
  /** Every applied-or-not event of the followed chat (keyed by chat id). */
  onEvent?: (chatId: string, ev: RunEvent) => void;
  /** The run ended and the persisted history was reloaded. */
  onSettled?: (chatId: string, chat: WireChat | null, run: ChatRunState) => void;
  /** Nothing is running in the followed chat (corrects stale statuses). */
  onIdle?: (chatId: string) => void;
  /** ``GET /chats/{id}`` (or its event stream) answered 404: the chat was
   *  deleted, e.g. in another window (deletes are not broadcast). */
  onChatMissing?: (chatId: string) => void;
};

type LoopEntry = {
  chatId: string;
  controller: AbortController;
  active: boolean;
  rewake: boolean;
};

export type SessionStreamView = {
  run: ChatRunState | null;
  chat: WireChat | null;
  chatError: string | null;
  connection: ConnectionState;
  /** (Re)start following ``chatId`` if it is (still) the open chat, e.g.
   *  after ``POST /messages`` returned 202 or the status stream reported a
   *  new run. No-op while a subscription for it is already active. */
  wake: (chatId: string) => void;
  /** Re-fetch ``GET /chats/{id}`` for the open chat. */
  reload: () => Promise<void>;
};

/**
 * Follow the open chat's server-owned run. All state lives in ``store``
 * keyed by chat id; switching chats aborts the previous subscription, and
 * anything it still delivers lands in its own chat's slot only.
 */
export function useSessionStream(
  api: SessionsApi,
  store: RunStore,
  chatId: string | null,
  handlers: SessionStreamHandlers = {},
): SessionStreamView {
  useSyncExternalStore(store.subscribe, store.getVersion, store.getVersion);
  const handlersRef = useRef(handlers);
  handlersRef.current = handlers;
  const loopRef = useRef<LoopEntry | null>(null);
  const openChatRef = useRef(chatId);
  openChatRef.current = chatId;

  const start = useCallback(
    (id: string) => {
      const cur = loopRef.current;
      if (cur && cur.chatId === id && cur.active) {
        // The loop may be about to exit (it just saw ``idle``/``run_end``):
        // make it go round once more so a run that started meanwhile is
        // never left unobserved.
        cur.rewake = true;
        return;
      }
      cur?.controller.abort();
      const controller = new AbortController();
      const entry: LoopEntry = { chatId: id, controller, active: true, rewake: false };
      loopRef.current = entry;
      void followChat({
        api,
        store,
        chatId: id,
        signal: controller.signal,
        onEvent: (cid, ev) => handlersRef.current.onEvent?.(cid, ev),
        onSettled: (cid, chat, run) => handlersRef.current.onSettled?.(cid, chat, run),
        onIdle: (cid) => handlersRef.current.onIdle?.(cid),
        onMissing: (cid) => handlersRef.current.onChatMissing?.(cid),
      }).finally(() => {
        entry.active = false;
        if (entry.rewake && loopRef.current === entry && !controller.signal.aborted) {
          startRef.current(id);
        }
      });
    },
    [api, store],
  );
  const startRef = useRef(start);
  startRef.current = start;

  const reloadChat = useCallback(
    async (id: string) => {
      const token = store.beginLoad(id);
      try {
        store.setChat(id, await api.loadChat(id), token);
      } catch (e) {
        store.setChatError(id, e instanceof Error ? e.message : String(e));
        if (isChatNotFound(e)) handlersRef.current.onChatMissing?.(id);
      }
    },
    [api, store],
  );

  useEffect(() => {
    if (!chatId) return;
    void reloadChat(chatId);
    start(chatId);
    return () => {
      const cur = loopRef.current;
      if (cur && cur.chatId === chatId) {
        cur.controller.abort();
        loopRef.current = null;
      }
    };
  }, [chatId, reloadChat, start]);

  const wake = useCallback(
    (id: string) => {
      if (id && id === openChatRef.current) start(id);
    },
    [start],
  );

  const reload = useCallback(async () => {
    if (chatId) await reloadChat(chatId);
  }, [chatId, reloadChat]);

  return {
    run: chatId ? store.getRun(chatId) : null,
    chat: chatId ? store.getChat(chatId) : null,
    chatError: chatId ? store.getChatError(chatId) : null,
    connection: chatId ? store.getConnection(chatId) : "idle",
    wake,
    reload,
  };
}
