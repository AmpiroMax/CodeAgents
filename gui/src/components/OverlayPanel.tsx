import { useEffect, useRef, type ReactNode } from "react";
import "./OverlayPanel.css";

export function OverlayPanel({
  label, heading, closeLabel, width, height, toolbar, actions, onClose, children,
}: {
  label: string;
  heading: string;
  closeLabel: string;
  width: string;
  height: string;
  toolbar: ReactNode;
  actions?: ReactNode;
  onClose: () => void;
  children: ReactNode;
}) {
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        closeRef.current();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="overlay-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div aria-label={label} className="overlay-panel" role="dialog" style={{ width, height }}>
        <header className="overlay-panel-header">
          <div className="overlay-panel-heading">{heading}</div>
          {toolbar}
          <span className="composer-spacer" />
          {actions}
          <button aria-label={closeLabel} className="plan-viewer-close" onClick={onClose} type="button">
            esc
          </button>
        </header>
        <div className="overlay-panel-body">{children}</div>
      </div>
    </div>
  );
}
