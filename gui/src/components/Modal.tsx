import { useEffect, useId, useRef, type ReactNode } from "react";

/**
 * In-app modal shell. Used instead of ``window.prompt/confirm`` (which do
 * nothing inside the WKWebView launcher). Owns Esc while open; the global
 * shortcut handler stands down whenever a modal is mounted.
 */
export function Modal({
  title,
  children,
  onClose,
  className = "",
  width = 440,
  closeOnEscape = true,
}: {
  title?: ReactNode;
  children: ReactNode;
  onClose: () => void;
  className?: string;
  width?: number;
  /** ``false``: the dialog handles Esc itself (the permission prompt rejects). */
  closeOnEscape?: boolean;
}) {
  const titleId = useId();
  const panelRef = useRef<HTMLDivElement | null>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  const escRef = useRef(closeOnEscape);
  escRef.current = closeOnEscape;

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape" && escRef.current) {
        event.preventDefault();
        onCloseRef.current();
      }
    };
    window.addEventListener("keydown", onKey);
    // Focus the first field (or the panel) so Esc/Enter reach the dialog.
    const panel = panelRef.current;
    if (panel && !panel.contains(document.activeElement)) {
      const first = panel.querySelector<HTMLElement>("[data-autofocus], input, textarea, select");
      (first ?? panel).focus();
    }
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div
      className="modal-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
      role="presentation"
    >
      <div
        aria-labelledby={title ? titleId : undefined}
        aria-modal="true"
        className={`modal ${className}`.trim()}
        ref={panelRef}
        role="dialog"
        style={{ width: `min(${width}px, calc(100vw - 32px))` }}
        tabIndex={-1}
      >
        {title ? (
          <h2 className="modal-title" id={titleId}>
            {title}
          </h2>
        ) : null}
        {children}
      </div>
    </div>
  );
}
