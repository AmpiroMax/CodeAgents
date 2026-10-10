/**
 * Embed mode for the VS Code / Cursor extension
 * (``/ui/?embed=vscode&project=<id>&chat=<id>``, docs/api-sessions-v2.md).
 *
 * GUI → host: ``{type: "ready"}``, ``{type: "openFile", path, line?}``
 * Host → GUI: ``{type: "insertText", text}`` (plus the optional, additive
 * ``{type: "theme", kind?, vars?}`` so the host can forward its
 * ``--vscode-*`` colours — CSS variables don't cross the iframe boundary).
 */

export type EmbedParams = {
  embed: "vscode" | null;
  projectId: string | null;
  chatId: string | null;
  theme: "light" | "dark" | null;
  mock: boolean;
};

export function parseEmbedParams(search: string): EmbedParams {
  const q = new URLSearchParams(search.startsWith("?") ? search.slice(1) : search);
  const clean = (v: string | null) => {
    const t = (v ?? "").trim();
    return t ? t : null;
  };
  const embedRaw = (q.get("embed") ?? "").trim().toLowerCase();
  // Cursor hosts the same extension; accept its name as an alias.
  const embed = embedRaw === "vscode" || embedRaw === "cursor" ? "vscode" : null;
  const themeRaw = (q.get("theme") ?? "").trim().toLowerCase();
  const mockRaw = (q.get("mock") ?? "").trim().toLowerCase();
  return {
    embed,
    projectId: clean(q.get("project")),
    chatId: clean(q.get("chat")),
    theme: themeRaw === "light" || themeRaw === "dark" ? themeRaw : null,
    mock: mockRaw === "1" || mockRaw === "true",
  };
}

export type HostMessage =
  | { type: "insertText"; text: string }
  | { type: "theme"; kind: "light" | "dark" | null; vars: Record<string, string> };

export type GuiMessage = { type: "ready" } | { type: "openFile"; path: string; line?: number };

/** Validate a ``message`` event payload from the host. */
export function parseHostMessage(data: unknown): HostMessage | null {
  if (!data || typeof data !== "object") return null;
  const d = data as Record<string, unknown>;
  if (d.type === "insertText" && typeof d.text === "string") {
    return { type: "insertText", text: d.text };
  }
  if (d.type === "theme") {
    const vars: Record<string, string> = {};
    if (d.vars && typeof d.vars === "object") {
      for (const [k, v] of Object.entries(d.vars as Record<string, unknown>)) {
        // Only forward VS Code theme variables; never arbitrary CSS.
        if (/^--vscode-[a-zA-Z0-9-]+$/.test(k) && typeof v === "string" && v.length < 200) {
          vars[k] = v;
        }
      }
    }
    const kind = d.kind === "light" || d.kind === "dark" ? d.kind : null;
    return { type: "theme", kind, vars };
  }
  return null;
}

/** Who may drive the GUI: the VS Code / Cursor webview that embeds it
 *  (``vscode-webview://…``) or a page of our own origin. */
export function isTrustedHostOrigin(origin: unknown, ownOrigin: string): boolean {
  if (typeof origin !== "string" || !origin || origin === "null") return false;
  return origin.startsWith("vscode-webview://") || origin === ownOrigin;
}

export type HostMessageEvent = { origin: string; source: unknown; data: unknown };

export type HostMessageContext = {
  /** ``?embed=vscode`` — outside embed mode nothing is accepted. */
  embedded: boolean;
  /** ``window`` and ``window.parent``: only a real parent frame counts. */
  self: unknown;
  parent: unknown;
  /** ``window.location.origin``. */
  ownOrigin: string;
};

/** A ``message`` event from the host, or ``null`` when it must be ignored:
 *  not embedded, not sent by our parent frame, or from an untrusted origin
 *  (any page could frame the GUI and post ``insertText``). */
export function hostMessageFrom(event: HostMessageEvent, ctx: HostMessageContext): HostMessage | null {
  if (!ctx.embedded) return null;
  if (!ctx.parent || ctx.parent === ctx.self || event.source !== ctx.parent) return null;
  if (!isTrustedHostOrigin(event.origin, ctx.ownOrigin)) return null;
  return parseHostMessage(event.data);
}

/** Append inserted text to a composer draft (blank line between blocks). */
export function appendInsertedText(draft: string, text: string): string {
  if (!text) return draft;
  if (!draft.trim()) return text;
  const sep = draft.endsWith("\n\n") ? "" : draft.endsWith("\n") ? "\n" : "\n\n";
  return `${draft}${sep}${text}`;
}

type PostTarget = { postMessage: (message: unknown, targetOrigin: string) => void };

export function postToHost(message: GuiMessage, target: PostTarget | null | undefined): boolean {
  if (!target) return false;
  try {
    // The host webview origin is ``vscode-webview://…``; it validates the
    // payload shape itself, so a wildcard target origin is fine here.
    target.postMessage(message, "*");
    return true;
  } catch {
    return false;
  }
}

// ── file references (``path`` / ``path:line`` / ``path#L12``) ────────

const KNOWN_EXTENSIONS = new Set(
  (
    "ts tsx js jsx mjs cjs json jsonc md mdx txt rst py pyi ipynb rs go java kt kts swift m mm c h cc " +
    "cpp cxx hpp hh cs fs rb php pl lua r jl dart scala sc ex exs erl hrl hs ml mli nim zig v sv " +
    "html htm css scss sass less vue svelte astro xml svg csv tsv toml yaml yml ini cfg conf env " +
    "sh bash zsh fish ps1 bat sql graphql proto gradle cmake mk lock tex bib pdf log diff patch"
  ).split(" "),
);
const FILE_NAMES = new Set(["Makefile", "Dockerfile", "Gemfile", "Rakefile", "Procfile", "LICENSE"]);

export type FileRef = { path: string; line?: number };

/** Recognise a file reference in a short text (inline code, link href,
 *  tool argument). Returns null for URLs, prose and other non-paths. */
export function parseFileRef(raw: string): FileRef | null {
  let text = raw.trim();
  if (!text || text.length > 400 || /\s/.test(text)) return null;
  const fromFileUrl = text.startsWith("file://");
  if (fromFileUrl) {
    try {
      text = decodeURIComponent(text.slice("file://".length));
    } catch {
      return null;
    }
  } else if (/^[a-z][a-z0-9+.-]*:\/\//i.test(text) || text.startsWith("mailto:")) {
    return null;
  }
  let line: number | undefined;
  const hash = /#L(\d+)(?:-L?\d+)?$/.exec(text);
  if (hash) {
    line = Number(hash[1]);
    text = text.slice(0, hash.index);
  } else {
    const colon = /:(\d+)(?::\d+)?$/.exec(text);
    if (colon) {
      line = Number(colon[1]);
      text = text.slice(0, colon.index);
    }
  }
  if (!text || text.endsWith("/")) return null;
  // file:// URLs are explicit, so their (decoded) paths may contain spaces.
  const allowed = fromFileUrl ? /^[^\0<>"|?*\n]+$/ : /^[\w.~/\\@+-][\w.~/\\@+,=-]*$/;
  if (!allowed.test(text)) return null;
  const name = text.split(/[\\/]/).pop() ?? "";
  if (!name || name === "." || name === "..") return null;
  const dot = name.lastIndexOf(".");
  const ext = dot > 0 ? name.slice(dot + 1).toLowerCase() : "";
  const hasDir = /[\\/]/.test(text);
  const known = KNOWN_EXTENSIONS.has(ext) || FILE_NAMES.has(name);
  const plausibleExt = /^[a-z][a-z0-9]{0,7}$/.test(ext);
  if (!(known || (hasDir && plausibleExt) || (line !== undefined && plausibleExt))) return null;
  return line !== undefined && line > 0 ? { path: text, line } : { path: text };
}

/** Join a relative reference onto the chat's directory (``~`` is left to
 *  the host). Absolute paths are returned untouched. */
export function resolveFilePath(path: string, baseDir: string | null | undefined): string {
  if (!baseDir || path.startsWith("/") || path.startsWith("~") || /^[a-zA-Z]:[\\/]/.test(path)) {
    return path;
  }
  const base = baseDir.replace(/[\\/]+$/, "");
  const parts = `${base}/${path.replace(/^\.\//, "")}`.split("/");
  const out: string[] = [];
  for (const part of parts) {
    if (part === "." || (part === "" && out.length > 0)) continue;
    if (part === "..") {
      if (out.length > 1) out.pop();
      continue;
    }
    out.push(part);
  }
  return out.join("/") || "/";
}
