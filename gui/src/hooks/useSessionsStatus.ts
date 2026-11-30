import { useEffect, useRef, useState } from "react";
import { followStream } from "../lib/streamRetry";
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
    let everConnected = false;
    void followStream(signal => api.sessionsStream(signal), controller.signal, (event, first) => {
      if (first) {
        setConnected(true);
        if (everConnected) handlersRef.current.onReconnect?.();
        everConnected = true;
      }
      if (event.type !== "ping") handlersRef.current.onEvent(event);
    }, () => setConnected(false), 1000);
    return () => controller.abort();
  }, [api]);

  return { connected };
}
