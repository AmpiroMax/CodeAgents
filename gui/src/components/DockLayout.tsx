import { createContext, useContext, useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type PointerEvent, type ReactNode } from "react";
import { usePersistentState } from "../hooks/usePersistentState";
import {
  DEFAULT_DOCK, DOCK_EDGES, DOCK_PANES, measureDock, moveDockPane, parseDockArrangement, resizeDockDivider, resetDockDivider,
  type DockAnchor, type DockEdge, type DockPane, type DockRect, type DockArrangement, type DockDivider, type DockTarget,
} from "../lib/dockLayout";
import "./DockLayout.css";

const titles: Record<DockAnchor, string> = {
  chat: "Chat",
  projects: "Projects and chats",
  plan: "Рабочие шаги",
  inference: "Инференс",
  preview: "Preview",
  observations: "Наблюдения",
};

const closeLabels: Record<DockPane, string> = {
  projects: "Hide sidebar",
  plan: "Скрыть рабочие шаги",
  inference: "Скрыть панель инференса",
  preview: "Close preview",
  observations: "Закрыть наблюдения",
};

const directions: Record<DockEdge, { arrow: string; label: string }> = {
  top: { arrow: "↑", label: "Above" },
  bottom: { arrow: "↓", label: "Below" },
  left: { arrow: "←", label: "Left of" },
  right: { arrow: "→", label: "Right of" },
};
const compactOrder: DockPane[] = ["plan", "inference", "observations", "projects", "preview"];
const compactEdges: DockEdge[] = ["top", "bottom"];
const ChatMenuContext = createContext<ReactNode>(null);

export function DockChatMenu() {
  return useContext(ChatMenuContext);
}

type Props = {
  children: ReactNode;
  panes: Record<DockPane, ReactNode>;
  sidebarWidth: number;
  closePane: Record<DockPane, () => void>;
};

function destinationLabel({ anchor, edge }: DockTarget) {
  return `${directions[edge].label} ${titles[anchor]}`;
}

function position({ x, y, width, height }: DockRect): CSSProperties {
  // Geometry belongs to the pane. Inheriting it through a long chat makes WebKit
  // recalculate descendant styles even when only the pane position changes.
  return { left: x, top: y, width, height };
}

function DockMoveMenu({ pane, available, edges, onMove }: {
  pane: DockAnchor;
  available: DockAnchor[];
  edges: readonly DockEdge[];
  onMove: (pane: DockAnchor, destination: DockTarget) => void;
}) {
  const [menu, setMenu] = useState<{ left: number; top?: number; bottom?: number } | null>(null);
  const [anchor, setAnchor] = useState<DockAnchor>("chat");
  const control = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!menu) return;
    function dismissOutside(event: Event) {
      if (!control.current?.contains(event.target as Node)) setMenu(null);
    }
    function dismiss() { setMenu(null); }
    document.addEventListener("pointerdown", dismissOutside);
    document.addEventListener("focusin", dismissOutside);
    window.addEventListener("resize", dismiss);
    return () => {
      document.removeEventListener("pointerdown", dismissOutside);
      document.removeEventListener("focusin", dismissOutside);
      window.removeEventListener("resize", dismiss);
    };
  }, [menu]);

  const choices = available.filter((candidate) => candidate !== pane);
  const destination = choices.includes(anchor) ? anchor : choices[0];

  function close() {
    setMenu(null);
    trigger.current?.focus();
  }

  if (!destination) return null;
  return (
    <div className="dock-move" ref={control} onKeyDown={(event) => {
      if (event.key === "Escape" && menu) {
        event.stopPropagation();
        close();
      }
    }}>
      <button
        aria-controls={menu ? `dock-moves-${pane}` : undefined}
        aria-expanded={menu !== null}
        aria-label={`Move ${titles[pane]}`}
        className="icon-button dock-move-trigger"
        onClick={(event) => {
          if (menu) {
            setMenu(null);
            return;
          }
          const rect = event.currentTarget.getBoundingClientRect();
          const left = Math.max(8, Math.min(rect.right - 224, window.innerWidth - 232));
          const below = window.innerHeight - rect.bottom;
          setAnchor("chat");
          setMenu(below >= 170 || below >= rect.top
            ? { left, top: rect.bottom }
            : { left, bottom: window.innerHeight - rect.top });
        }}
        ref={trigger}
        title={`Move ${titles[pane]}`}
        type="button"
      >
        ⋯
      </button>
      {menu && <div className="dock-move-options" id={`dock-moves-${pane}`} style={menu}>
        <label>
          Destination pane
          <select value={destination} onChange={(event) => setAnchor(event.target.value as DockAnchor)}>
            {choices.map((candidate) => (
              <option key={candidate} value={candidate}>{titles[candidate]}</option>
            ))}
          </select>
        </label>
        {edges.map((edge) => {
          const target = { anchor: destination, edge };
          return <button key={edge} type="button" onClick={() => {
            onMove(pane, target);
            close();
          }}>
            <span aria-hidden="true">{directions[edge].arrow}</span>
            {destinationLabel(target)}
          </button>;
        })}
      </div>}
    </div>
  );
}

type Frame = { chat: DockRect; panes: Partial<Record<DockPane, DockRect & { lane: DockEdge }>> };
type GripGesture = { kind: "move"; pane: DockAnchor; active: boolean };
type SizeGesture = {
  kind: "resize"; divider: DockDivider | "compact"; axis: "x" | "y";
  initial: DockArrangement; fraction: number; compactDirection: number;
};
type Gesture = (GripGesture | SizeGesture) & { id: number; x: number; y: number };

function rectFor(frame: Frame, pane: DockAnchor) {
  return pane === "chat" ? frame.chat : frame.panes[pane];
}

function compactFrame(frame: Frame, pane: DockPane | undefined, width: number, height: number, fraction: number): Frame {
  const side = pane && frame.panes[pane]?.lane;
  if (!pane || !side) return { chat: { x: 0, y: 0, width, height }, panes: {} };
  const panelHeight = Math.round(height * fraction);
  const above = side === "top";
  const paneRect = { x: 0, y: above ? 0 : height - panelHeight, width, height: panelHeight, lane: side };
  return {
    chat: { x: 0, y: above ? panelHeight : 0, width, height: height - panelHeight },
    panes: { [pane]: paneRect },
  };
}

function pointerDestination(frame: Frame, anchors: DockAnchor[], pane: DockAnchor, x: number, y: number, compact: boolean): DockTarget | null {
  for (const anchor of anchors) {
    if (anchor === pane) continue;
    const rect = rectFor(frame, anchor);
    if (!rect || x < rect.x || x >= rect.x + rect.width || y < rect.y || y >= rect.y + rect.height) continue;
    const across = (x - rect.x) / rect.width;
    const down = (y - rect.y) / rect.height;
    const horizontal = !compact && Math.min(across, 1 - across) < Math.min(down, 1 - down);
    const edge = horizontal ? (across < 0.5 ? "left" : "right") : (down < 0.5 ? "top" : "bottom");
    return { anchor, edge };
  }
  return null;
}

export function DockLayout({ children, panes, sidebarWidth, closePane }: Props) {
  const [arrangement, setArrangement] = usePersistentState(
    "codeagents.dockArrangement", DEFAULT_DOCK, parseDockArrangement,
  );
  const [compactFraction, setCompactFraction] = usePersistentState("codeagents.compactPaneFraction", 0.38, (raw) => {
    const value = Number(raw);
    return Number.isFinite(value) && value > 0 && value < 1 ? value : 0.38;
  });
  const layout = useRef<HTMLDivElement>(null);
  const gesture = useRef<Gesture | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [dragging, setDragging] = useState<DockAnchor | null>(null);
  const [target, setTarget] = useState<DockTarget | null>(null);
  const [resizePreview, setResizePreview] = useState<DockArrangement | null>(null);
  const [fractionPreview, setFractionPreview] = useState<number | null>(null);
  const [compactPane, setCompactPane] = useState<DockPane | null>(null);
  const [announcement, setAnnouncement] = useState("");

  useLayoutEffect(() => {
    const element = layout.current;
    if (!element) return;
    const measure = ({ width, height }: DOMRectReadOnly) => {
      setSize((previous) => previous.width === width && previous.height === height ? previous : { width, height });
    };
    measure(element.getBoundingClientRect());
    const observer = new ResizeObserver(([entry]) => measure(entry.contentRect));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const available = compactOrder.filter((pane) => panes[pane] != null);
  const availableKey = available.join(",");
  const previousAvailable = useRef<string[]>([]);
  useEffect(() => {
    const current = availableKey.split(",");
    const appeared = compactOrder.find((pane) => current.includes(pane) && !previousAvailable.current.includes(pane));
    previousAvailable.current = current;
    if (appeared) setCompactPane(appeared);
  }, [availableKey]);
  const selected = compactPane && available.includes(compactPane) ? compactPane : available[0];
  const compact = size.width > 0 && size.width <= 760;
  const anchors: DockAnchor[] = ["chat", ...(compact ? (selected ? [selected] : []) : available)];
  const edges = compact ? compactEdges : DOCK_EDGES;
  const fraction = fractionPreview ?? compactFraction;

  function measure(current: DockArrangement) {
    return measureDock(current, available, size.width, size.height, sidebarWidth);
  }
  const measured = measure(resizePreview ?? arrangement);
  const frame = compact ? compactFrame(measured, selected, size.width, size.height, fraction) : measured;
  const pending = dragging && target && measure(moveDockPane(arrangement, dragging, target));
  const preview = pending && dragging && rectFor(compact ? compactFrame(pending, selected, size.width, size.height, fraction) : pending, dragging);

  function finishGesture() {
    gesture.current = null;
    setDragging(null);
    setTarget(null);
    setResizePreview(null);
    setFractionPreview(null);
  }

  useEffect(() => {
    const cancel = () => { if (gesture.current) finishGesture(); };
    // A conditional pane can close while it holds pointer capture.
    const release = (event: globalThis.PointerEvent) => {
      if (gesture.current?.id === event.pointerId) finishGesture();
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || !gesture.current) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      cancel();
    };
    window.addEventListener("keydown", onKey, true);
    window.addEventListener("blur", cancel);
    window.addEventListener("pointerup", release);
    window.addEventListener("pointercancel", release);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      window.removeEventListener("blur", cancel);
      window.removeEventListener("pointerup", release);
      window.removeEventListener("pointercancel", release);
    };
  }, []);

  function move(pane: DockAnchor, destination: DockTarget) {
    setArrangement((current) => moveDockPane(current, pane, destination));
    setAnnouncement(`${titles[pane]} moved ${destinationLabel(destination)}`);
  }

  function begin(event: PointerEvent<HTMLElement>) {
    if (!event.isPrimary || event.button !== 0 || gesture.current) return;
    const element = event.target;
    if (!(element instanceof Element)) return;
    const grip = element.closest(".dock-grip, .dock-pane-header");
    if (!grip || element.closest("button, select, input, .dock-move") || anchors.length < 2) return;
    const pane = grip.closest<HTMLElement>("[data-pane]")?.dataset.pane as DockAnchor;
    if (!anchors.includes(pane)) return;
    gesture.current = { kind: "move", pane, id: event.pointerId, x: event.clientX, y: event.clientY, active: false };
    element.setPointerCapture(event.pointerId);
  }

  function locate(event: PointerEvent, pane: DockAnchor) {
    const bounds = layout.current!.getBoundingClientRect();
    return pointerDestination(frame, anchors, pane, event.clientX - bounds.left, event.clientY - bounds.top, compact);
  }

  function compactSize(start: number, delta: number) {
    const minimum = Math.min(112, size.height / 3);
    return Math.min(size.height - minimum, Math.max(minimum, start * size.height + delta)) / Math.max(1, size.height);
  }

  function resize(active: SizeGesture, delta: number, commit: boolean) {
    if (active.divider === "compact") {
      const value = compactSize(active.fraction, active.compactDirection * delta);
      if (commit) setCompactFraction(value);
      else setFractionPreview(value);
    } else {
      const next = resizeDockDivider(active.initial, active.divider, delta);
      if (commit) setArrangement(next);
      else setResizePreview(next);
    }
  }

  function onPointerMove(event: PointerEvent) {
    const active = gesture.current;
    if (!active || active.id !== event.pointerId) return;
    const dx = event.clientX - active.x, dy = event.clientY - active.y;
    if (active.kind === "resize") {
      resize(active, active.axis === "x" ? dx : dy, false);
      return;
    }
    if (!active.active && Math.hypot(dx, dy) < 4) return;
    active.active = true;
    setDragging(active.pane);
    const next = locate(event, active.pane);
    setTarget((old) => old?.anchor === next?.anchor && old?.edge === next?.edge ? old : next);
  }

  function onPointerUp(event: PointerEvent) {
    const active = gesture.current;
    if (!active || active.id !== event.pointerId) return;
    if (active.kind === "move" && active.active) {
      const destination = locate(event, active.pane);
      if (destination) move(active.pane, destination);
    }
    if (active.kind === "resize") {
      const delta = active.axis === "x" ? event.clientX - active.x : event.clientY - active.y;
      if (delta) resize(active, delta, true);
    }
    finishGesture();
  }

  const compactAbove = frame.chat.y > 0;
  function separator(divider: DockDivider | "compact", rect: DockRect, axis: "x" | "y", before: DockAnchor, after: DockAnchor) {
    const state: SizeGesture = {
      kind: "resize", divider, axis, initial: arrangement, fraction: compactFraction, compactDirection: compactAbove ? 1 : -1,
    };
    return <div className="dock-resize" role="separator" key={divider === "compact" ? "compact" : divider.id}
      aria-label={`Resize ${titles[before]} / ${titles[after]}`}
      aria-orientation={axis === "x" ? "vertical" : "horizontal"}
      aria-valuenow={Math.round(divider === "compact" ? (compactAbove ? fraction : 1 - fraction) * 100 : 100 * divider.offset / divider.size)}
      data-before={before} data-after={after} style={position(rect)} tabIndex={0}
      onPointerDown={(event) => {
        if (!event.isPrimary || event.button !== 0 || gesture.current) return;
        event.preventDefault();
        gesture.current = { ...state, id: event.pointerId, x: event.clientX, y: event.clientY };
        event.currentTarget.setPointerCapture(event.pointerId);
      }}
      onDoubleClick={() => divider === "compact" ? setCompactFraction(0.38) : setArrangement(resetDockDivider(arrangement, divider))}
      onKeyDown={(event) => {
        const keys = axis === "x" ? ["ArrowLeft", "ArrowRight"] : ["ArrowUp", "ArrowDown"];
        if (!keys.includes(event.key)) return;
        event.preventDefault();
        resize(state, event.key === keys[0] ? -16 : 16, true);
      }}
    />;
  }
  function menu(pane: DockAnchor) {
    return <DockMoveMenu available={anchors} edges={edges} pane={pane} onMove={move} />;
  }

  return (
    <div className="dock-layout" ref={layout} data-dragging={dragging ?? undefined}
      data-resizing={resizePreview || fractionPreview !== null ? "" : undefined}
      onPointerDown={begin} onPointerMove={onPointerMove} onPointerUp={onPointerUp}
      onLostPointerCapture={(event) => { if (gesture.current?.id === event.pointerId) finishGesture(); }}
      onPointerCancel={finishGesture}>
      <div className="dock-chat" data-pane="chat" style={position(frame.chat)}>
        <ChatMenuContext.Provider value={menu("chat")}>{children}</ChatMenuContext.Provider>
      </div>
      {DOCK_PANES.map((pane) => {
        const rect = frame.panes[pane] ?? measured.panes[pane];
        if (!rect) return null;
        return (
          <section aria-label={titles[pane]} className="dock-pane" data-pane={pane} data-side={rect.lane}
            hidden={compact && pane !== selected} key={pane} style={position(rect)}>
            <div className="dock-pane-header">
              <div className="dock-grip" title={`Drag ${titles[pane]}`}>
                <span className="dock-grip-dots" aria-hidden="true">⠿</span>
                <span className="dock-grip-title">{titles[pane]}</span>
              </div>
              {compact && pane === selected && available.length > 1 && <div className="dock-compact-picker">
                <select aria-label="Visible dock pane" value={selected} onChange={(event) => setCompactPane(event.target.value as DockPane)}>
                  {available.map((item) => <option key={item} value={item}>{titles[item]}</option>)}
                </select>
              </div>}
              {menu(pane)}
              <button aria-label={closeLabels[pane]} title={closeLabels[pane]} className="icon-button dock-close"
                onClick={closePane[pane]} type="button">×</button>
            </div>
            <div className="dock-pane-content" tabIndex={pane === "plan" || pane === "inference" || pane === "observations" ? 0 : undefined}>
              {panes[pane]}
            </div>
          </section>
        );
      })}
      {compact ? selected && separator("compact", {
        x: 0, y: (compactAbove ? frame.chat.y : frame.chat.height) - 4, width: size.width, height: 8,
      }, "y", compactAbove ? selected : "chat", compactAbove ? "chat" : selected)
        : measured.dividers.map((bar) => separator(bar, bar.rect, bar.axis, bar.before, bar.after))}
      {dragging && (
        <div aria-hidden="true" className="dock-drop-layer">
          {anchors.filter((anchor) => anchor !== dragging).map((anchor) => {
            const rect = rectFor(frame, anchor);
            return rect && <div className="dock-drop-region" data-anchor={anchor} key={anchor} style={position(rect)}>
              {edges.map((edge) => <span className="dock-edge-marker" key={edge} data-edge={edge}
                data-active={target?.anchor === anchor && target.edge === edge}>{directions[edge].arrow}</span>)}
            </div>;
          })}
          {target && preview && <div className="dock-drop-preview" style={position(preview)}>
            <span>{destinationLabel(target)}</span>
          </div>}
        </div>
      )}
      <span className="dock-announcement" role="status">{announcement}</span>
    </div>
  );
}
