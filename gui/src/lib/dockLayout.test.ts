import { describe, expect, it } from "vitest";
import {
  DEFAULT_DOCK, DOCK_EDGES, DOCK_PANES, measureDock, moveDockPane, parseDockArrangement,
  resetDockDivider, resizeDockDivider, type DockArrangement, type DockPane,
} from "./dockLayout";

function measure(layout = DEFAULT_DOCK, visible: readonly DockPane[] = DOCK_PANES, width = 1440, height = 900) {
  return measureDock(layout, visible, width, height, 280);
}

function reload(layout: DockArrangement) {
  return parseDockArrangement(JSON.stringify(layout));
}

describe("dock arrangement", () => {
  it("defaults to the saved sidebar width and a short plan row above inference", () => {
    expect(parseDockArrangement("{}")).toEqual(DEFAULT_DOCK);
    const geometry = measure(DEFAULT_DOCK, ["projects", "plan", "inference"]);
    expect(geometry.panes.projects).toMatchObject({ lane: "left", x: 0, width: 280 });
    expect(geometry.chat.x).toBe(280);
    expect(geometry.panes.plan).toMatchObject({ lane: "right", y: 0, height: 300 });
    expect(geometry.panes.inference).toMatchObject({ lane: "right", y: 300, height: 600 });
    expect(measureDock(DEFAULT_DOCK, ["projects"], 1440, 900, 360).panes.projects?.width).toBe(360);
  });

  it("migrates old side arrays in order and adds missing panes once", () => {
    const layout = parseDockArrangement('{"left":["preview","removed","preview"],"right":["inference","preview"]}');
    expect(layout.version).toBe(3);
    const { panes } = measure(layout);
    expect(panes.preview).toMatchObject({ lane: "left", y: 0, height: 450 });
    expect(panes.projects).toMatchObject({ lane: "left", y: 450, height: 450 });
    expect(panes.inference).toMatchObject({ lane: "right", y: 0, height: 300 });
    expect(panes.plan).toMatchObject({ lane: "right", y: 300, height: 300 });
    expect(panes.observations).toMatchObject({ lane: "right", y: 600, height: 300 });
    expect(reload(layout)).toEqual(layout);
  });

  it("keeps migrated stacks even when plan is followed by two other panes", () => {
    const layout = parseDockArrangement('{"left":["projects"],"right":["plan","inference"]}');
    const { panes } = measure(layout, ["projects", "plan", "inference", "observations"]);
    expect(panes.plan?.height).toBe(300);
    expect(panes.inference?.height).toBe(300);
    expect(panes.observations?.height).toBe(300);
  });

  it("migrates mixed v2 splits and preserves the workspace blocks above and below chat", () => {
    const layout = parseDockArrangement(JSON.stringify({
      version: 2,
      left: { axis: "x", tiles: ["observations", "plan", "retired"] },
      right: "plan",
      top: "inference",
      bottom: "preview",
    }));
    const { chat, panes, dividers } = measure(layout);
    expect(panes.observations?.x).toBe(0);
    expect(panes.plan?.x).toBe(panes.observations?.width);
    expect(panes.projects?.y).toBe(panes.plan?.height);
    expect(panes.inference).toMatchObject({ lane: "top", x: chat.x, width: chat.width, y: 0, height: chat.y });
    expect(panes.preview).toMatchObject({ lane: "bottom", x: chat.x, width: chat.width, y: chat.y + chat.height });
    expect(dividers).toHaveLength(5);
    expect(reload(layout)).toEqual(layout);
  });

  it("repairs v3 layouts with duplicate or missing leaves", () => {
    const layout = parseDockArrangement(JSON.stringify({
      version: 3,
      root: { axis: "x", ratio: 2, before: "plan", after: { axis: "y", before: "plan", after: "removed" } },
    }));
    const { chat, panes, dividers } = measure(layout);
    expect(Object.keys(panes).sort()).toEqual([...DOCK_PANES].sort());
    expect(chat.width).toBeGreaterThan(0);
    expect(dividers).toHaveLength(5);
    expect(reload(layout)).toEqual(layout);
  });

  it.each(DOCK_EDGES)("moves Chat to the %s edge of a pane", (edge) => {
    const layout = moveDockPane(DEFAULT_DOCK, "chat", { anchor: "plan", edge });
    const { chat, panes } = measure(layout);
    const plan = panes.plan!;
    const gaps = {
      left: plan.x - (chat.x + chat.width),
      right: chat.x - (plan.x + plan.width),
      top: plan.y - (chat.y + chat.height),
      bottom: chat.y - (plan.y + plan.height),
    };
    expect(gaps[edge]).toBeCloseTo(0);
    expect(reload(layout)).toEqual(layout);
  });

  it("inserts a new split exactly beside the leaf being targeted", () => {
    const layout = moveDockPane(DEFAULT_DOCK, "observations", { anchor: "plan", edge: "left" });
    const { panes, chat } = measure(layout);
    expect(panes.observations!.x + panes.observations!.width).toBeCloseTo(panes.plan!.x);
    expect(panes.observations?.height).toBe(panes.plan?.height);
    expect(panes.observations?.y).toBe(panes.plan?.y);
    expect(panes.observations?.x).toBeCloseTo(chat.x + chat.width);
    expect(panes.inference?.width).toBeCloseTo(panes.plan!.width + panes.observations!.width);
  });

  it("places one panel above Chat and another below it", () => {
    const top = moveDockPane(DEFAULT_DOCK, "plan", { anchor: "chat", edge: "top" });
    const both = moveDockPane(top, "preview", { anchor: "chat", edge: "bottom" });
    const { panes, chat } = measure(both);
    expect(panes.plan).toMatchObject({ x: chat.x, width: chat.width, y: 0, height: chat.y, lane: "top" });
    expect(panes.preview).toMatchObject({ x: chat.x, width: chat.width, y: chat.y + chat.height, lane: "bottom" });
    expect(panes.projects).toMatchObject({ x: 0, width: chat.x, height: 900 });
    expect(panes.inference?.x).toBeCloseTo(chat.x + chat.width);
    expect(measure(both, ["projects", "inference"]).chat).toMatchObject({ y: 0, height: 900 });
  });

  it("keeps Chat visible when every other pane is closed", () => {
    const moved = moveDockPane(DEFAULT_DOCK, "chat", { anchor: "preview", edge: "right" });
    expect(measure(moved, [])).toEqual({
      chat: { x: 0, y: 0, width: 1440, height: 900 }, panes: {}, dividers: [],
    });
  });

  it("ignores self-targets and keeps the saved divider when the split is already in place", () => {
    const split = moveDockPane(DEFAULT_DOCK, "plan", { anchor: "chat", edge: "top" });
    const [divider] = measure(split, ["plan"]).dividers;
    const resized = resizeDockDivider(split, divider, 40);
    expect(moveDockPane(resized, "chat", { anchor: "chat", edge: "bottom" })).toBe(resized);
    expect(moveDockPane(resized, "plan", { anchor: "chat", edge: "top" })).toBe(resized);
  });
});

describe("dock dividers", () => {
  it("centers eight-pixel dividers at their split and identifies the touching tiles", () => {
    const { chat, panes, dividers } = measure(DEFAULT_DOCK, ["projects", "plan", "inference"]);
    const sidebar = dividers.find((divider) => divider.before === "projects")!;
    expect(sidebar).toMatchObject({
      axis: "x", rect: { x: chat.x - 4, y: 0, width: 8, height: 900 }, before: "projects", after: "chat",
    });
    const rows = dividers.find((divider) => divider.axis === "y")!;
    expect(rows).toMatchObject({
      rect: { x: panes.plan!.x, y: panes.inference!.y - 4, width: panes.plan!.width, height: 8 },
      before: "plan", after: "inference",
    });
  });

  it("resizes a vertical split, scales its ratio with the window, and resets to the saved sidebar width", () => {
    const [divider] = measure(DEFAULT_DOCK, ["projects"]).dividers;
    const moved = resizeDockDivider(DEFAULT_DOCK, divider, 100);
    expect(measure(moved, ["projects"]).chat.x).toBeCloseTo(380);
    expect(measure(reload(moved), ["projects"], 1800).chat.x).toBeCloseTo(475);
    const [resizedDivider] = measure(moved, ["projects"]).dividers;
    expect(resizedDivider.id).toBe(divider.id);
    expect(resetDockDivider(moved, resizedDivider)).toEqual(DEFAULT_DOCK);
  });

  it("keeps resized rows and their descendant ratios when panels close and reopen", () => {
    const layout = measure(DEFAULT_DOCK, ["plan", "inference", "preview"]);
    const inner = layout.dividers.find((divider) => divider.before === "inference" && divider.after === "preview")!;
    const resized = resizeDockDivider(DEFAULT_DOCK, inner, 70);
    const visible = measure(resized, ["plan", "inference", "preview"]);
    expect(visible.panes.inference?.height).toBeCloseTo(370);
    expect(visible.panes.preview?.height).toBeCloseTo(230);
    expect(measure(resized, ["plan", "preview"]).dividers.some((divider) => divider.id === inner.id)).toBe(false);
    expect(measure(reload(resized), ["plan", "inference", "preview"])).toEqual(visible);
  });

  it("clips resize deltas to subtree minimums in both directions", () => {
    const layout = moveDockPane(DEFAULT_DOCK, "plan", { anchor: "chat", edge: "top" });
    const [divider] = measure(layout, ["plan"]).dividers;
    const larger = measure(resizeDockDivider(layout, divider, 2000), ["plan"]);
    const smaller = measure(resizeDockDivider(layout, divider, -2000), ["plan"]);
    expect(larger.chat.height).toBeCloseTo(260);
    expect(smaller.panes.plan?.height).toBeCloseTo(96);
  });

  it("shares undersized space and leaves no resize range when neither minimum fits", () => {
    const geometry = measure(DEFAULT_DOCK, ["projects"], 100, 120);
    const [divider] = geometry.dividers;
    expect(geometry.chat.width).toBeGreaterThan(0);
    expect(geometry.panes.projects?.width).toBeGreaterThan(0);
    expect(geometry.panes.projects!.width + geometry.chat.width).toBeCloseTo(100);
    expect(divider.minOffset).toBe(divider.maxOffset);
    expect(resizeDockDivider(DEFAULT_DOCK, divider, 8)).toBe(DEFAULT_DOCK);
  });

  it("does not update a different split when controls hold a stale divider", () => {
    const [oldDivider] = measure(DEFAULT_DOCK, ["projects"]).dividers;
    const moved = moveDockPane(DEFAULT_DOCK, "projects", { anchor: "chat", edge: "top" });
    expect(resizeDockDivider(moved, oldDivider, 40)).toBe(moved);
    expect(resetDockDivider(moved, oldDivider)).toBe(moved);
  });
});
