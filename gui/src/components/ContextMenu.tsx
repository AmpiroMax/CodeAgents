import { useEffect, useLayoutEffect, useRef, useState } from "react";

export type MenuItem = {
  id: string;
  label: string;
  danger?: boolean;
  disabled?: boolean;
  onSelect: () => void;
};

export type MenuRequest = { x: number; y: number; items: MenuItem[] };

/** Small floating menu for sidebar rows (right-click or the ``…`` button). */
export function ContextMenu({ request, onClose }: { request: MenuRequest; onClose: () => void }) {
  const ref = useRef<HTMLDivElement | null>(null);
  const [pos, setPos] = useState({ left: request.x, top: request.y });
  const [active, setActive] = useState(-1);
  const activeRef = useRef(active);
  activeRef.current = active;

  // Keep the menu inside the viewport.
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const { innerWidth, innerHeight } = window;
    const r = el.getBoundingClientRect();
    setPos({
      left: Math.max(4, Math.min(request.x, innerWidth - r.width - 4)),
      top: Math.max(4, Math.min(request.y, innerHeight - r.height - 4)),
    });
    el.focus();
  }, [request.x, request.y]);

  useEffect(() => {
    const onDown = (event: MouseEvent) => {
      if (ref.current && !ref.current.contains(event.target as Node)) onClose();
    };
    const onKey = (event: KeyboardEvent) => {
      const enabled = request.items.filter((i) => !i.disabled);
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        const dir = event.key === "ArrowDown" ? 1 : -1;
        setActive((i) => (i + dir + enabled.length) % Math.max(1, enabled.length));
      } else if (event.key === "Enter") {
        const item = enabled[activeRef.current];
        if (item) {
          event.preventDefault();
          onClose();
          item.onSelect();
        }
      }
    };
    const close = () => onClose();
    window.addEventListener("mousedown", onDown, true);
    window.addEventListener("keydown", onKey);
    window.addEventListener("blur", close);
    window.addEventListener("resize", close);
    return () => {
      window.removeEventListener("mousedown", onDown, true);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("blur", close);
      window.removeEventListener("resize", close);
    };
  }, [onClose, request.items]);

  const enabled = request.items.filter((i) => !i.disabled);
  return (
    <div
      className="context-menu"
      ref={ref}
      role="menu"
      style={{ left: pos.left, top: pos.top }}
      tabIndex={-1}
    >
      {request.items.map((item) => (
        <button
          className={`context-menu-item${item.danger ? " danger" : ""}${
            enabled[active]?.id === item.id ? " active" : ""
          }`}
          disabled={item.disabled}
          key={item.id}
          onClick={() => {
            onClose();
            item.onSelect();
          }}
          onMouseEnter={() => setActive(enabled.findIndex((i) => i.id === item.id))}
          role="menuitem"
          type="button"
        >
          {item.label}
        </button>
      ))}
    </div>
  );
}
