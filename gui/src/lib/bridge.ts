/**
 * JS ↔ native bridge for the macOS WKWebView launcher
 * (scripts/macos/CodeAgentsApp.swift).
 *
 * GUI → native: ``window.webkit.messageHandlers.codeagents.postMessage(msg)``
 *   - ``{type: "pickFolder", requestId}`` → NSOpenPanel (directories only)
 *   - ``{action: "quit"}``                 → stop services and exit
 * native → GUI: ``window.__codeagentsBridge.resolve(requestId, path | null)``
 *
 * The launcher also injects ``window.__codeagentsNative = {features: [...]}``
 * at document start, so the GUI can hide "Browse…" in hosts (or older app
 * builds) that can't answer ``pickFolder``.
 */

type NativeHandler = { postMessage: (message: unknown) => void };

export type BridgeResolver = {
  resolve: (requestId: string, value: string | null) => void;
};

export type BridgeHost = {
  webkit?: { messageHandlers?: { codeagents?: NativeHandler } };
  __codeagentsBridge?: BridgeResolver;
  __codeagentsNative?: { features?: unknown };
};

declare global {
  interface Window {
    webkit?: { messageHandlers?: { codeagents?: NativeHandler } };
    __codeagentsBridge?: BridgeResolver;
    __codeagentsNative?: { features?: unknown };
  }
}

export function nativeHandler(host: BridgeHost | null | undefined): NativeHandler | null {
  const h = host?.webkit?.messageHandlers?.codeagents;
  return h && typeof h.postMessage === "function" ? h : null;
}

/** Does the native host support ``feature`` (e.g. ``"pickFolder"``)? */
export function hasNativeFeature(host: BridgeHost | null | undefined, feature: string): boolean {
  if (!nativeHandler(host)) return false;
  const features = host?.__codeagentsNative?.features;
  // No feature list → assume a launcher that predates it but has the handler.
  if (!Array.isArray(features)) return true;
  return features.includes(feature);
}

export type Bridge = {
  /** Native folder picker. Resolves to the chosen path, or null when the
   *  user cancelled or no native host is available. */
  pickFolder: () => Promise<string | null>;
  /** Ask the launcher to quit. Returns false when not running natively. */
  quit: () => boolean;
  /** Called by the native side (via ``window.__codeagentsBridge``). */
  resolve: (requestId: string, value: string | null) => void;
  pendingCount: () => number;
};

export function createBridge(host: BridgeHost): Bridge {
  const pending = new Map<string, (value: string | null) => void>();
  let counter = 0;

  const resolve = (requestId: string, value: string | null) => {
    const done = pending.get(String(requestId));
    if (!done) return; // unknown or already answered
    pending.delete(String(requestId));
    done(typeof value === "string" && value.length > 0 ? value : null);
  };

  return {
    pickFolder() {
      const handler = nativeHandler(host);
      if (!handler || !hasNativeFeature(host, "pickFolder")) return Promise.resolve(null);
      counter += 1;
      const requestId = `pick-${Date.now().toString(36)}-${counter}`;
      return new Promise<string | null>((done) => {
        pending.set(requestId, done);
        try {
          handler.postMessage({ type: "pickFolder", requestId });
        } catch {
          pending.delete(requestId);
          done(null);
        }
      });
    },
    quit() {
      const handler = nativeHandler(host);
      if (!handler) return false;
      try {
        handler.postMessage({ action: "quit" });
        return true;
      } catch {
        return false;
      }
    },
    resolve,
    pendingCount: () => pending.size,
  };
}

let singleton: Bridge | null = null;

/** Install ``window.__codeagentsBridge`` once and return the bridge. */
export function installBridge(host: BridgeHost = window): Bridge {
  if (singleton) return singleton;
  const bridge = createBridge(host);
  host.__codeagentsBridge = { resolve: bridge.resolve };
  singleton = bridge;
  return bridge;
}
