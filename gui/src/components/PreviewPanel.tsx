import { useCallback, useEffect, useRef, useState } from "react";
import {
  PREVIEW_POLL_MS,
  PREVIEW_SANDBOX,
  PreviewError,
  fetchPreview,
  frameSrc,
  type PreviewInfo,
} from "../lib/preview";
import "./devux.css";

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

/**
 * Side panel showing a workspace HTML page (e.g. the ``index.html`` the agent
 * just built) in a sandboxed frame. Polls the page folder's change stamp and
 * reloads after edits. ``suggested`` is the newest page the agent wrote.
 */
export function PreviewPanel({
  base,
  chatId,
  suggested,
  onClose,
}: {
  base: string;
  chatId: string | null;
  suggested: string | null;
  onClose: () => void;
}) {
  const [path, setPath] = useState<string | null>(null);
  const [info, setInfo] = useState<PreviewInfo | null>(null);
  const [candidates, setCandidates] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [manualReload, setManualReload] = useState(0);
  const lastSuggested = useRef<string | null>(null);

  // A page the agent just wrote takes over (once per new suggestion).
  useEffect(() => {
    if (suggested && suggested !== lastSuggested.current) {
      lastSuggested.current = suggested;
      setPath(suggested);
    }
  }, [suggested]);

  useEffect(() => {
    setPath(null);
    setInfo(null);
    setError(null);
    setCandidates([]);
  }, [chatId]);

  const load = useCallback(
    async (list: boolean) => {
      if (!chatId) return;
      try {
        const next = await fetchPreview(base, chatId, { path, list });
        setError(null);
        if (next.candidates) setCandidates(next.candidates);
        // Same page and stamp → keep the object so the frame doesn't reload.
        setInfo((cur) =>
          cur && cur.url === next.url && cur.stamp === next.stamp && cur.path === next.path ? cur : next,
        );
      } catch (e) {
        if (path && e instanceof PreviewError && e.status === 404) {
          setPath(null); // the chosen page is gone: fall back to the default one
          return;
        }
        setError(errorText(e));
      }
    },
    [base, chatId, path],
  );

  useEffect(() => {
    void load(true);
    const timer = window.setInterval(() => {
      if (document.visibilityState !== "hidden") void load(false);
    }, PREVIEW_POLL_MS);
    return () => window.clearInterval(timer);
  }, [load]);

  const src = info ? frameSrc(base, info) : null;
  const options = info?.path && !candidates.includes(info.path) ? [info.path, ...candidates] : candidates;

  return (
    <aside aria-label="Preview" className="preview-panel">
      <div className="preview-toolbar">
        <strong className="preview-title">Preview</strong>
        {options.length > 0 ? (
          <select
            aria-label="Page"
            className="preview-select"
            onChange={(e) => setPath(e.target.value)}
            value={info?.path ?? ""}
          >
            {options.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        ) : null}
        <span className="composer-spacer" />
        <button
          className="icon-button preview-action"
          disabled={!src}
          onClick={() => setManualReload((n) => n + 1)}
          title="Reload"
          type="button"
        >
          ↻
        </button>
        {src ? (
          <a className="preview-action" href={src} rel="noreferrer" target="_blank" title="Open in a browser tab">
            ↗
          </a>
        ) : null}
        <button aria-label="Close preview" className="icon-button" onClick={onClose} title="Close" type="button">
          ✕
        </button>
      </div>
      {!chatId ? (
        <div className="preview-empty">Open a chat to preview pages of its project.</div>
      ) : error ? (
        <div className="preview-empty modal-error">{error}</div>
      ) : info && !info.url ? (
        <div className="preview-empty">
          No HTML page in this project yet. Ask the agent to build one (e.g. an <code>index.html</code>).
        </div>
      ) : src ? (
        <iframe
          className="preview-frame"
          key={`${src}#${manualReload}`}
          referrerPolicy="no-referrer"
          sandbox={PREVIEW_SANDBOX}
          src={src}
          title={info?.path ?? "preview"}
        />
      ) : (
        <div className="preview-empty">Loading…</div>
      )}
    </aside>
  );
}
