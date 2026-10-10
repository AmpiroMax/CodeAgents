import { useCallback, useEffect, useRef } from "react";
import { hostMessageFrom, postToHost, type EmbedParams, type GuiMessage } from "../lib/embed";

let readySent = false;

/**
 * Talk to the VS Code / Cursor host when embedded: announce ``ready``,
 * receive ``insertText`` (and optional theme variables), send ``openFile``.
 */
export function useEmbedHost(
  params: EmbedParams,
  handlers: {
    onInsertText: (text: string) => void;
    onThemeKind?: (kind: "light" | "dark") => void;
  },
): { post: (message: GuiMessage) => boolean } {
  const embedded = params.embed !== null;
  const handlersRef = useRef(handlers);
  handlersRef.current = handlers;

  const target = useCallback(() => {
    if (!embedded || typeof window === "undefined") return null;
    return window.parent && window.parent !== window ? window.parent : null;
  }, [embedded]);

  useEffect(() => {
    if (!embedded) return;
    const root = document.documentElement;
    root.dataset.embed = params.embed ?? "";
    const onMessage = (event: MessageEvent) => {
      // Only our host frame (the VS Code webview) may drive the composer.
      const msg = hostMessageFrom(event, {
        embedded: params.embed === "vscode",
        self: window,
        parent: window.parent,
        ownOrigin: window.location.origin,
      });
      if (!msg) return;
      if (msg.type === "insertText") {
        handlersRef.current.onInsertText(msg.text);
        return;
      }
      for (const [k, v] of Object.entries(msg.vars)) root.style.setProperty(k, v);
      if (msg.kind) handlersRef.current.onThemeKind?.(msg.kind);
    };
    window.addEventListener("message", onMessage);
    if (!readySent) {
      readySent = postToHost({ type: "ready" }, target());
    }
    return () => {
      window.removeEventListener("message", onMessage);
    };
  }, [embedded, params.embed, target]);

  const post = useCallback((message: GuiMessage) => postToHost(message, target()), [target]);
  return { post };
}
