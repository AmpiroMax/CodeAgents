/**
 * API token for the CodeAgents HTTP API (src/codeagents/surfaces/http/auth.py).
 *
 * The server puts the token into the /ui/ shell as
 * ``<meta name="codeagents-api-token">`` (plus an HttpOnly cookie). The GUI
 * sends it as ``Authorization: Bearer`` on every request to the API: the
 * cookie alone is not sent when VS Code iframes the GUI. ``installAuthFetch``
 * wraps ``fetch`` once at startup, so every call site — present and future —
 * is covered. Media URLs (``<audio src>``) cannot carry a header and get
 * ``?token=`` instead (``withTokenParam``).
 *
 * Other sources, in order: ``/ui/?token=…`` (a LAN client pasting it once;
 * kept for the tab session), then ``VITE_CODEAGENTS_API_TOKEN`` for the Vite
 * dev server.
 */

export const TOKEN_META = "codeagents-api-token";
const STORAGE_KEY = "codeagents.apiToken";

export type TokenSources = {
  meta?: string | null;
  query?: string | null;
  stored?: string | null;
  env?: string | null;
};

export function pickToken(sources: TokenSources): string | null {
  for (const value of [sources.meta, sources.query, sources.stored, sources.env]) {
    const v = (value ?? "").trim();
    if (v) return v;
  }
  return null;
}

function envToken(): string | null {
  const v = import.meta.env?.VITE_CODEAGENTS_API_TOKEN;
  return typeof v === "string" && v.trim() ? v.trim() : null;
}

let cached: string | null | undefined;

/** The token for this page, or null when the server does not need one. */
export function apiToken(): string | null {
  if (cached !== undefined) return cached;
  if (typeof document === "undefined" || typeof window === "undefined") {
    cached = envToken();
    return cached;
  }
  const meta = document.querySelector(`meta[name="${TOKEN_META}"]`)?.getAttribute("content");
  const params = new URLSearchParams(window.location.search);
  const query = params.get("token");
  let stored: string | null = null;
  try {
    stored = window.sessionStorage.getItem(STORAGE_KEY);
  } catch {
    stored = null;
  }
  cached = pickToken({ meta, query, stored, env: envToken() });
  if (query) {
    try {
      if (cached === query.trim()) window.sessionStorage.setItem(STORAGE_KEY, cached);
    } catch {
      // private mode: keep it for this page only
    }
    // Don't leave the token in the address bar / history.
    params.delete("token");
    const search = params.toString();
    window.history.replaceState(
      window.history.state,
      "",
      `${window.location.pathname}${search ? `?${search}` : ""}${window.location.hash}`,
    );
  }
  return cached;
}

/** Is ``url`` a request to the CodeAgents API at ``base`` ("" = same origin)? */
export function isApiRequest(url: string, base: string, origin: string): boolean {
  if (base) return url === base || url.startsWith(`${base}/`) || url.startsWith(`${base}?`);
  if (url.startsWith("/") && !url.startsWith("//")) return true;
  try {
    return new URL(url).origin === origin;
  } catch {
    return false;
  }
}

/** ``url`` with ``token=`` added (for media elements that cannot send headers). */
export function withTokenParam(url: string, token: string | null = apiToken()): string {
  if (!token) return url;
  const hashAt = url.indexOf("#");
  const head = hashAt >= 0 ? url.slice(0, hashAt) : url;
  const hash = hashAt >= 0 ? url.slice(hashAt) : "";
  const sep = head.includes("?") ? "&" : "?";
  return `${head}${sep}token=${encodeURIComponent(token)}${hash}`;
}

type FetchFn = typeof fetch;

/** A ``fetch`` that adds ``Authorization: Bearer <token>`` to API requests. */
export function authFetch(inner: FetchFn, base: string, token: string, origin: string): FetchFn {
  return (input: RequestInfo | URL, init?: RequestInit) => {
    const url =
      typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    if (!isApiRequest(url, base, origin)) return inner(input, init);
    if (typeof input !== "string" && !(input instanceof URL)) {
      const req = new Request(input, init);
      if (!req.headers.has("Authorization")) req.headers.set("Authorization", `Bearer ${token}`);
      return inner(req);
    }
    const headers = new Headers(init?.headers);
    if (!headers.has("Authorization")) headers.set("Authorization", `Bearer ${token}`);
    return inner(input, { ...init, headers });
  };
}

let installed = false;

/** Wrap the global ``fetch`` once; a no-op when there is no token. */
export function installAuthFetch(base: string): void {
  if (installed) return;
  const token = apiToken();
  if (!token || typeof globalThis.fetch !== "function") return;
  const origin = typeof window !== "undefined" ? window.location.origin : "";
  globalThis.fetch = authFetch(globalThis.fetch.bind(globalThis), base, token, origin);
  installed = true;
}
