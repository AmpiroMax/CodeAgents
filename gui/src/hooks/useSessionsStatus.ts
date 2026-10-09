import { useEffect, useRef, useState } from "react";
import { abortableSleep } from "../lib/chatSubscription";
import { reconnectDelay } from "../lib/runState";
import type { SessionsApi, SessionsEvent } from "../lib/sessionsApi";

/**
 * Subscribe to ``GET /sessions/stream`` (live statuses, inbox and title
 * updates for the sidebar). Reconnects with backoff; ``onReconnect`` fires
 * after every successful re-connect so callers can resync lists that may
 * have changed while the stream was down.
 */
export function useSessionsStatus(
  api: SessionsApi,
  handlers: {
    onEvent: (ev: SessionsEvent) => void;
    onReconnect?: () => void;
  },
): { connected: boolean } {
  const [connected, setConnected] = useState(false);
  const handlersRef = useRef(handlers);
  handlersRef.current = handlers;

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    void (async () => {
      let failures = 0;
      let everConnected = false;
      while (!signal.aborted) {
        try {
          let first = true;
          for await (const ev of api.sessionsStream(signal)) {
            if (first) {
              first = false;
              failures = 0;
              setConnected(true);
              if (everConnected) handlersRef.current.onReconnect?.();
              everConnected = true;
            }
            if (ev.type !== "ping") handlersRef.current.onEvent(ev);
          }
        } catch {
          // dropped or refused — fall through to backoff
        }
        if (signal.aborted) return;
        setConnected(false);
        failures += 1;
        // Keep retrying slowly forever: the backend may still be booting.
        await abortableSleep(Math.max(1000, reconnectDelay(failures)), signal);
      }
    })();
    return () => controller.abort();
  }, [api]);

  return { connected };
}
