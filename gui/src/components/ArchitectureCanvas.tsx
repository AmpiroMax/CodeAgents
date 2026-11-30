import { createContext, useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { initialCamera, zoomAt } from "../lib/architectureMap";

const OpenNode = createContext<(target: string) => void>(() => {});

export function DiagramNode({ x, y, width = 140, label, note, measured, target }: {
  x: number; y: number; width?: number; label: string; note?: string; measured?: boolean;
  target?: string;
}) {
  const navigate = useContext(OpenNode);
  const open = target === undefined ? undefined : () => navigate(target);
  return <g transform={`translate(${x} ${y})`} className="arch-node" data-measured={!!measured}
    data-detail={target} role={open ? "button" : "group"} aria-label={[label, note].filter(Boolean).join(" · ")}
    tabIndex={open ? 0 : undefined} onClick={open} onKeyDown={event => {
      if (open && (event.key === "Enter" || event.key === " ")) {
        event.preventDefault(); event.stopPropagation(); event.currentTarget.ownerSVGElement?.focus(); open();
      }
    }}>
    <rect width={width} height={note ? 54 : 36} rx={7} />
    <text x={width / 2} y={23} textAnchor="middle">{label}</text>
    {note && <text className="arch-node-note" x={width / 2} y={42} textAnchor="middle">{note}</text>}
  </g>;
}

export function ArchitectureCanvas({ children, back, canBack, enter, locationKey, compact, height }: {
  children: ReactNode; locationKey: string; compact: boolean; height: number; back: () => void; canBack: boolean; enter: (target: string) => void;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<{ id: number; x: number; y: number; moved: boolean } | null>(null);
  const suppressClick = useRef(false);
  const [camera, renderCamera] = useState(initialCamera);
  const current = useRef(initialCamera);
  useLayoutEffect(() => {
    current.current = initialCamera;
    renderCamera(initialCamera);
  }, [locationKey]);
  const actions = useRef({ back, enter, canBack });
  actions.current = { back, enter, canBack };
  const point = (clientX: number, clientY: number) => {
    const matrix = svg.current?.getScreenCTM();
    return matrix ? new DOMPoint(clientX, clientY).matrixTransform(matrix.inverse()) : null;
  };
  function setCamera(next: typeof initialCamera) {
    current.current = next;
    renderCamera(next);
  }
  const pan = (x: number, y: number) => setCamera({ ...current.current, x: current.current.x + x, y: current.current.y + y });
  const zoom = (factor: number) => setCamera(zoomAt(current.current, 300, height / 2, factor));
  useEffect(() => {
    const element = svg.current;
    if (!element) return;
    // A new diagram starts at 1×, between the entry and return thresholds.
    const magnify = (x: number, y: number, factor: number) => {
      const p = point(x, y);
      if (!p) return;
      const next = zoomAt(current.current, p.x, p.y, factor);
      const hit = document.elementFromPoint(x, y)?.closest("[data-detail]");
      const target = hit && element.contains(hit) ? hit.getAttribute("data-detail") : null;
      if (factor > 1 && next.scale >= 1.55 && target !== null) actions.current.enter(target);
      else if (factor < 1 && next.scale <= 0.72 && actions.current.canBack) actions.current.back();
      else setCamera(next);
    };
    // Safari delivers native trackpad magnification as gesture events.
    let gestureScale = 0;
    type Gesture = Event & { scale: number; clientX: number; clientY: number };
    const gestureStart = (e: Event) => { e.preventDefault(); gestureScale = 1; };
    const gestureChange = (e: Event) => {
      e.preventDefault();
      const { scale, clientX, clientY } = e as Gesture;
      if (scale > 0) magnify(clientX, clientY, scale / (gestureScale || 1));
      gestureScale = scale;
    };
    const gestureEnd = (e: Event) => { e.preventDefault(); gestureScale = 0; };
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      if (gestureScale) return;
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 240 : 1;
      if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY) && !e.ctrlKey) {
        const scale = element.getScreenCTM()?.a ?? 1;
        pan(-(e.deltaX || e.deltaY) * unit / scale, -(e.shiftKey ? 0 : e.deltaY) * unit / scale);
      } else magnify(e.clientX, e.clientY, Math.exp(-0.006 * e.deltaY * unit));
    };
    element.addEventListener("wheel", wheel, { passive: false });
    element.addEventListener("gesturestart", gestureStart, { passive: false });
    element.addEventListener("gesturechange", gestureChange, { passive: false });
    element.addEventListener("gestureend", gestureEnd, { passive: false });
    return () => {
      element.removeEventListener("wheel", wheel);
      element.removeEventListener("gesturestart", gestureStart);
      element.removeEventListener("gesturechange", gestureChange);
      element.removeEventListener("gestureend", gestureEnd);
    };
  }, []);
  return <div className="arch-canvas">
    <svg viewBox={compact ? `120 0 360 ${height}` : `0 0 600 ${height}`} ref={svg} tabIndex={0} aria-label="Интерактивная схема архитектуры"
      onKeyDown={e => {
        switch (e.key) {
          case "+": case "=": zoom(1.25); break;
          case "-": zoom(0.8); break;
          case "ArrowLeft": pan(30, 0); break;
          case "ArrowRight": pan(-30, 0); break;
          case "ArrowUp": pan(0, 30); break;
          case "ArrowDown": pan(0, -30); break;
          case "Home": setCamera(initialCamera); break;
          case "Backspace": if (canBack) back(); break;
          default: return;
        }
        e.preventDefault(); e.stopPropagation();
      }}
      onPointerDown={e => {
        if (e.button !== 0 || !e.isPrimary) return;
        const p = point(e.clientX, e.clientY);
        if (p) drag.current = { id: e.pointerId, x: p.x, y: p.y, moved: false };
        suppressClick.current = false;
      }} onPointerMove={e => {
        const start = drag.current, p = point(e.clientX, e.clientY);
        if (!p || !start || start.id !== e.pointerId) return;
        const dx = p.x - start.x, dy = p.y - start.y;
        if (!start.moved && Math.hypot(dx, dy) < 4) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        pan(dx, dy); drag.current = { id: start.id, x: p.x, y: p.y, moved: true };
      }} onPointerUp={() => { suppressClick.current = !!drag.current?.moved; drag.current = null; }}
      onPointerLeave={() => { if (!drag.current?.moved) drag.current = null; }}
      onPointerCancel={() => { drag.current = null; }}
      onClickCapture={e => { if (suppressClick.current) { e.stopPropagation(); suppressClick.current = false; } }}>
      <OpenNode.Provider value={enter}><g data-camera="" transform={`translate(${camera.x} ${camera.y}) scale(${camera.scale})`}>{children}</g></OpenNode.Provider>
    </svg>
    <div className="arch-tools">
      <button aria-label="Уменьшить" onClick={() => zoom(0.8)}>−</button>
      <button aria-label="Сбросить масштаб и положение" onClick={() => setCamera(initialCamera)}>{Math.round(camera.scale * 100)}%</button>
      <button aria-label="Увеличить" onClick={() => zoom(1.25)}>+</button>
      <span />
      {([["←", "влево", 32, 0], ["↑", "вверх", 0, 32], ["↓", "вниз", 0, -32], ["→", "вправо", -32, 0]] as const)
        .map(([glyph, name, x, y]) => <button key={name} aria-label={`Обзор ${name}`} onClick={() => pan(x, y)}>{glyph}</button>)}
    </div>
  </div>;
}
