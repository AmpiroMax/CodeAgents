import { describe, expect, it } from "vitest";
import { appendStreamRow, wireMessagesToTimeline, type TimelineItem } from "./timeline";
import { toolImageRef } from "./toolImage";

const result = JSON.stringify({ attachment_id: "snapshot-1", mime: "image/png", name: "diagram.png" });

function imageFrom(items: TimelineItem[]) {
  const item = items.find((entry) => entry.kind === "tool" && entry.status === "done");
  return item?.kind === "tool" ? toolImageRef(item.name, item.output) : null;
}

describe("show_image attachments", () => {
  it("reads the same image reference from live and restored tool results", () => {
    const started = appendStreamRow([], { type: "tool_call_start", name: "show_image", _id: "call-1" });
    const live = appendStreamRow(started, { type: "tool_result", name: "show_image", _id: "call-1", result });
    const restored = wireMessagesToTimeline([
      { index: 1, role: "function", name: "show_image", function_call_id: "call-1",
        content: [{ type: "function", function: result }] },
    ]);
    expect(imageFrom(live)).toEqual({ id: "snapshot-1", mime: "image/png", name: "diagram.png" });
    expect(imageFrom(restored)).toEqual(imageFrom(live));
  });

  it.each([
    ["show_image", '{"error":"File not found"}'],
    ["show_image", result.replace("snapshot-1", "../other")],
    ["show_image", result.replace("image/png", "image/svg+xml")],
    ["show_image", result.slice(0, -1)],
    ["view_image", result],
  ])("keeps unrecognized %s output as text", (name, output) => {
    expect(toolImageRef(name, output)).toBeNull();
  });
});
