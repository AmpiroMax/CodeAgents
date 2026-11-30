export const DOCK_PANES = ["projects", "plan", "inference", "preview", "observations"] as const;
export type DockPane = (typeof DOCK_PANES)[number];

export const DOCK_SIDES = ["left", "right"] as const;
export type DockSide = (typeof DOCK_SIDES)[number];
export const DOCK_EDGES = ["left", "right", "top", "bottom"] as const;
export type DockEdge = (typeof DOCK_EDGES)[number];
export type DockAnchor = DockPane | "chat";
export type DockTarget = { anchor: DockAnchor; edge: DockEdge };

type Axis = "x" | "y";
type DockTile = DockAnchor | DockSplit;
type DockSplit = {
  axis: Axis;
  before: DockTile;
  after: DockTile;
  ratio?: number;
  sizing?: DockEdge | "stack";
};

export type DockArrangement = { version: 3; root: DockTile };

function axisOf(edge: DockEdge): Axis {
  return edge === "left" || edge === "right" ? "x" : "y";
}

function firstEdge(edge: DockEdge): boolean {
  return edge === "left" || edge === "top";
}

function stack(axis: Axis, tiles: DockTile[]): DockTile | null {
  return tiles.reduceRight<DockTile | null>((after, before) => (
    after === null ? before : { axis, before, after, sizing: "stack" }
  ), null);
}

function surroundChat(lanes: Record<DockEdge, DockTile | null>): DockTile {
  let root: DockTile = "chat";
  for (const edge of ["bottom", "top", "right", "left"] as const) {
    const tile = lanes[edge];
    if (tile !== null) root = beside(root, tile, edge, edge);
  }
  return root;
}

export const DEFAULT_DOCK: DockArrangement = {
  version: 3,
  root: surroundChat({
    left: "projects", right: stack("y", ["plan", "inference", "preview", "observations"]), top: null, bottom: null,
  }),
};

function beside(anchor: DockTile, tile: DockTile, edge: DockEdge, sizing?: DockEdge): DockSplit {
  const before = firstEdge(edge) ? tile : anchor;
  const after = firstEdge(edge) ? anchor : tile;
  return { axis: axisOf(edge), before, after, ...(sizing ? { sizing } : {}) };
}

function isPane(value: unknown): value is DockPane {
  return DOCK_PANES.some((pane) => pane === value);
}

function isAxis(value: unknown): value is Axis {
  return value === "x" || value === "y";
}

function isEdge(value: unknown): value is DockEdge {
  return DOCK_EDGES.some((edge) => edge === value);
}

function replace(tile: DockTile, anchor: DockAnchor, replacement: DockTile): DockTile {
  if (typeof tile === "string") return tile === anchor ? replacement : tile;
  const before = replace(tile.before, anchor, replacement);
  const after = replace(tile.after, anchor, replacement);
  return before === tile.before && after === tile.after ? tile : { ...tile, before, after };
}

export function parseDockArrangement(raw: string): DockArrangement {
  const saved = JSON.parse(raw);
  const seen = new Set<DockAnchor>();

  function readAnchor(value: unknown, allowChat: boolean): DockAnchor | null {
    if (!isPane(value) && !(allowChat && value === "chat")) return null;
    if (seen.has(value)) return null;
    seen.add(value);
    return value;
  }

  function readTree(value: unknown): DockTile | null {
    if (typeof value === "string") return readAnchor(value, true);
    if (!value || typeof value !== "object") return null;
    const { axis, before, after, ratio, sizing } = value as Partial<Record<keyof DockSplit, unknown>>;
    if (!isAxis(axis)) return null;
    const first = readTree(before);
    const second = readTree(after);
    if (first === null || second === null) return first ?? second;
    return {
      axis, before: first, after: second,
      ...(typeof ratio === "number" && ratio > 0 && ratio < 1 ? { ratio } : {}),
      ...(sizing === "stack" || (isEdge(sizing) && axisOf(sizing) === axis) ? { sizing } : {}),
    };
  }

  function readLegacyTree(value: unknown): DockTile | null {
    if (typeof value === "string") return readAnchor(value, false);
    if (!value || typeof value !== "object") return null;
    const { axis, tiles } = value as { axis?: unknown; tiles?: unknown };
    if (!isAxis(axis) || !Array.isArray(tiles)) return null;
    return stack(axis, tiles.map(readLegacyTree).filter((tile) => tile !== null));
  }

  if (saved?.version === 3) {
    let root = readTree(saved.root);
    if (root === null || root === "chat") return DEFAULT_DOCK;
    if (!seen.has("chat")) root = beside("chat", root, "right");
    if (!seen.has("projects")) root = replace(root, "chat", beside("chat", "projects", "left", "left"));
    let previous: DockAnchor = "chat";
    for (const pane of DOCK_PANES) {
      if (pane === "projects") continue;
      if (!seen.has(pane)) root = replace(root, previous, beside(previous, pane, previous === "chat" ? "right" : "bottom"));
      previous = pane;
    }
    return { version: 3, root };
  }

  const lanes: Record<DockEdge, DockTile | null> = { left: null, right: null, top: null, bottom: null };
  for (const edge of DOCK_EDGES) {
    const value: unknown = saved?.[edge];
    if (saved?.version === 2) lanes[edge] = readLegacyTree(value);
    else if (Array.isArray(value)) lanes[edge] = readLegacyTree({ axis: axisOf(edge) === "x" ? "y" : "x", tiles: value });
  }
  const projects = seen.has("projects") ? [] : ["projects"] as const;
  const right = DOCK_PANES.filter((pane) => pane !== "projects" && !seen.has(pane));
  lanes.left = stack("y", [lanes.left, ...projects].filter((tile) => tile !== null));
  lanes.right = stack("y", [lanes.right, ...right].filter((tile) => tile !== null));
  return { version: 3, root: surroundChat(lanes) };
}

function contains(tile: DockTile, anchor: DockAnchor): boolean {
  return typeof tile === "string" ? tile === anchor : contains(tile.before, anchor) || contains(tile.after, anchor);
}

function remove(tile: DockTile, anchor: DockAnchor): DockTile | null {
  if (typeof tile === "string") return tile === anchor ? null : tile;
  const before = remove(tile.before, anchor);
  const after = remove(tile.after, anchor);
  if (before === null || after === null) return before ?? after;
  return before === tile.before && after === tile.after ? tile : { ...tile, before, after };
}

function alreadyBeside(tile: DockTile, pane: DockAnchor, { anchor, edge }: DockTarget): boolean {
  if (typeof tile === "string") return false;
  const before = firstEdge(edge) ? pane : anchor;
  const after = firstEdge(edge) ? anchor : pane;
  return (tile.axis === axisOf(edge) && tile.before === before && tile.after === after)
    || alreadyBeside(tile.before, pane, { anchor, edge }) || alreadyBeside(tile.after, pane, { anchor, edge });
}

export function moveDockPane(layout: DockArrangement, pane: DockAnchor, target: DockTarget): DockArrangement {
  const { anchor, edge } = target;
  if (pane === anchor || !contains(layout.root, anchor) || alreadyBeside(layout.root, pane, target)) return layout;
  const root = remove(layout.root, pane);
  if (root === null || root === layout.root) return layout;
  return { ...layout, root: replace(root, anchor, beside(anchor, pane, edge)) };
}

export type DockRect = { x: number; y: number; width: number; height: number };

export type DockDivider = {
  id: string;
  axis: Axis;
  rect: DockRect;
  before: DockAnchor;
  after: DockAnchor;
  path: string;
  size: number;
  offset: number;
  minOffset: number;
  maxOffset: number;
};

type VisibleTile = {
  anchors: DockAnchor[];
  minWidth: number;
  minHeight: number;
} & ({ pane: DockAnchor } | { split: DockSplit; before: VisibleTile; after: VisibleTile; path: string });

function visibleTree(tile: DockTile, visible: readonly DockPane[], path = ""): VisibleTile | null {
  if (typeof tile === "string") {
    if (tile === "chat") return { pane: tile, anchors: [tile], minWidth: 320, minHeight: 260 };
    if (!visible.includes(tile)) return null;
    return { pane: tile, anchors: [tile], minWidth: 144, minHeight: 96 };
  }
  const before = visibleTree(tile.before, visible, path + "0");
  const after = visibleTree(tile.after, visible, path + "1");
  if (before === null || after === null) return before ?? after;
  return {
    split: tile, before, after, path,
    anchors: [...before.anchors, ...after.anchors],
    minWidth: tile.axis === "x" ? before.minWidth + after.minWidth : Math.max(before.minWidth, after.minWidth),
    minHeight: tile.axis === "y" ? before.minHeight + after.minHeight : Math.max(before.minHeight, after.minHeight),
  };
}

function stackCount(tile: VisibleTile, axis: Axis): number {
  if ("pane" in tile || tile.split.axis !== axis || tile.split.sizing !== "stack") return 1;
  return stackCount(tile.before, axis) + stackCount(tile.after, axis);
}

function tileKey(tile: DockTile): string {
  return typeof tile === "string" ? tile : `${tile.axis}(${tileKey(tile.before)},${tileKey(tile.after)})`;
}

function dividerId(split: DockSplit, path: string): string {
  return `${path}:${tileKey(split)}`;
}

export function measureDock(
  layout: DockArrangement, visible: readonly DockPane[], width: number, height: number, sidebarWidth: number,
) {
  const workspace = { x: 0, y: 0, width: Math.max(0, width), height: Math.max(0, height) };
  let chat = workspace;
  const panes: Partial<Record<DockPane, DockRect & { lane: DockEdge }>> = {};
  const dividers: DockDivider[] = [];

  function defaultOffset(tile: Extract<VisibleTile, { split: DockSplit }>, size: number, parentStack?: Axis): number {
    const { split, before, after } = tile;
    if (split.sizing === "stack") {
      const first = stackCount(before, split.axis);
      const second = stackCount(after, split.axis);
      if (parentStack !== "y" && split.axis === "y" && first === 1 && second === 1 && "pane" in before && before.pane === "plan") {
        return size / 3;
      }
      return size * first / (first + second);
    }

    const edge = split.sizing;
    if (edge) {
      const first = firstEdge(edge);
      const dock = first ? before : after;
      const center = first ? after : before;
      if (center.anchors.includes("chat")) {
        const dockSize = split.axis === "y"
          ? Math.min(320, workspace.height * 0.30)
          : preferredSideWidth(dock);
        return first ? dockSize : size - dockSize;
      }
    }
    return size / 2;
  }

  function preferredSideWidth(dock: VisibleTile): number {
    if (dock.anchors.includes("projects")) return Math.min(sidebarWidth, workspace.width * 0.34);
    if (dock.anchors.includes("preview")) return Math.min(900, workspace.width * 0.38);
    return Math.min(304, workspace.width * 0.34);
  }

  function adjacent(anchors: DockAnchor[], axis: Axis, coordinate: number, center: number, before: boolean): DockAnchor {
    return anchors.find((anchor) => {
      const rect = anchor === "chat" ? chat : panes[anchor]!;
      const start = axis === "x" ? rect.x : rect.y;
      const extent = axis === "x" ? rect.width : rect.height;
      const across = axis === "x" ? rect.y : rect.x;
      const acrossExtent = axis === "x" ? rect.height : rect.width;
      return Math.abs(start + (before ? extent : 0) - coordinate) < 0.001
        && across <= center && across + acrossExtent >= center;
    }) ?? anchors[0];
  }

  function place(tile: VisibleTile, rect: DockRect, lane: DockEdge, parentStack?: Axis) {
    if ("pane" in tile) {
      if (tile.pane === "chat") chat = rect;
      else panes[tile.pane] = { ...rect, lane };
      return;
    }

    const { split, before, after, path } = tile;
    const horizontal = split.axis === "x";
    const size = horizontal ? rect.width : rect.height;
    const minBefore = horizontal ? before.minWidth : before.minHeight;
    const minAfter = horizontal ? after.minWidth : after.minHeight;
    const minOffset = Math.min(minBefore, size * minBefore / (minBefore + minAfter));
    const maxOffset = Math.max(minOffset, size - minAfter);
    const desired = split.ratio === undefined ? defaultOffset(tile, size, parentStack) : size * split.ratio;
    const offset = Math.min(maxOffset, Math.max(minOffset, desired));
    const beforeRect = horizontal ? { ...rect, width: offset } : { ...rect, height: offset };
    const afterRect = horizontal
      ? { ...rect, x: rect.x + offset, width: size - offset }
      : { ...rect, y: rect.y + offset, height: size - offset };

    const stackAxis = split.sizing === "stack" ? split.axis : undefined;
    const beforeLane = after.anchors.includes("chat") ? (horizontal ? "left" : "top") : lane;
    const afterLane = before.anchors.includes("chat") ? (horizontal ? "right" : "bottom") : lane;
    place(before, beforeRect, beforeLane, stackAxis);
    place(after, afterRect, afterLane, stackAxis);
    const coordinate = horizontal ? afterRect.x : afterRect.y;
    const center = horizontal ? rect.y + rect.height / 2 : rect.x + rect.width / 2;
    if (rect.width > 0 && rect.height > 0) {
      dividers.push({
        id: dividerId(split, path),
        axis: split.axis,
        rect: horizontal
          ? { ...rect, x: coordinate - 4, width: 8 }
          : { ...rect, y: coordinate - 4, height: 8 },
        before: adjacent(before.anchors, split.axis, coordinate, center, true),
        after: adjacent(after.anchors, split.axis, coordinate, center, false),
        path, size, offset, minOffset, maxOffset,
      });
    }
  }

  const root = visibleTree(layout.root, visible);
  if (root) place(root, workspace, "right");
  return { chat, panes, dividers };
}

function setDividerRatio(layout: DockArrangement, divider: DockDivider, ratio: number | undefined): DockArrangement {
  function update(tile: DockTile, depth: number): DockTile {
    if (typeof tile === "string") return tile;
    if (depth === divider.path.length) {
      if (divider.id !== dividerId(tile, divider.path) || ratio === tile.ratio) return tile;
      if (ratio !== undefined) return { ...tile, ratio };
      const reset = { ...tile };
      delete reset.ratio;
      return reset;
    }
    const side = divider.path[depth] === "0" ? "before" : "after";
    const child = update(tile[side], depth + 1);
    return child === tile[side] ? tile : { ...tile, [side]: child };
  }
  const root = update(layout.root, 0);
  return root === layout.root ? layout : { ...layout, root };
}

export function resizeDockDivider(layout: DockArrangement, divider: DockDivider, deltaPixels: number): DockArrangement {
  if (!Number.isFinite(deltaPixels) || divider.size <= 0) return layout;
  const offset = Math.min(divider.maxOffset, Math.max(divider.minOffset, divider.offset + deltaPixels));
  if (offset === divider.offset) return layout;
  return setDividerRatio(layout, divider, offset / divider.size);
}

export function resetDockDivider(layout: DockArrangement, divider: DockDivider): DockArrangement {
  return setDividerRatio(layout, divider, undefined);
}
