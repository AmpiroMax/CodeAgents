/**
 * Live preview of a workspace HTML page (``GET /chats/{id}/preview``). The
 * server hands out a ``/preview/<token>/<path>`` URL scoped to the chat's
 * workspace and a ``stamp`` (newest mtime in the page's folder); the panel
 * polls the stamp and reloads the frame when it moves.
 */
import { FILE_WRITE_TOOLS, fileWriteResult } from "./toolPresentation";
import type { TimelineItem } from "./timeline";

export type PreviewInfo = {
  root: string;
  path: string | null;
  url: string | null;
  stamp: number | null;
  candidates?: string[];
};

/** Same flags as the server's CSP ``sandbox`` — never ``allow-same-origin``:
 *  the page is served from the GUI's origin and must not reach the GUI or
 *  the API. */
export const PREVIEW_SANDBOX = "allow-scripts allow-forms allow-modals allow-pointer-lock";

export const PREVIEW_POLL_MS = 1500;

export class PreviewError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

export async function fetchPreview(
  base: string,
  chatId: string,
  opts: { path?: string | null; list?: boolean } = {},
): Promise<PreviewInfo> {
  const q = new URLSearchParams();
  if (opts.path) q.set("path", opts.path);
  if (opts.list) q.set("list", "1");
  const qs = q.toString();
  const r = await fetch(`${base}/chats/${encodeURIComponent(chatId)}/preview${qs ? `?${qs}` : ""}`);
  if (!r.ok) {
    let message = `HTTP ${r.status}`;
    try {
      const j = (await r.json()) as { message?: string; error?: string };
      message = j.message || j.error || message;
    } catch {
      // not JSON
    }
    throw new PreviewError(message, r.status);
  }
  return (await r.json()) as PreviewInfo;
}

/** Frame URL; the stamp busts the cache so a moved stamp reloads the page. */
export function frameSrc(base: string, info: PreviewInfo): string | null {
  if (!info.url) return null;
  return `${base}${info.url}${info.stamp !== null ? `?v=${Math.round(info.stamp * 1000)}` : ""}`;
}

/** The newest ``.html`` file the agent wrote in ``items`` (to offer it). */
export function lastWrittenHtml(items: TimelineItem[]): string | null {
  for (let i = items.length - 1; i >= 0; i -= 1) {
    const item = items[i];
    if (!item || item.kind !== "tool" || !FILE_WRITE_TOOLS.has(item.name) || item.status !== "done") continue;
    const result = fileWriteResult(item.name, item.output);
    if (result?.needsTarget) continue;
    if (result?.path) {
      if (/\.html?$/i.test(result.path)) return result.path;
      continue;
    }
    try {
      const args = JSON.parse(item.args || "{}") as { path?: unknown };
      if (typeof args.path === "string" && /\.html?$/i.test(args.path)) return args.path;
    } catch {
      // partial / non-JSON args
    }
  }
  return null;
}
