import { afterEach, describe, expect, it, vi } from "vitest";
import { EditDecisionError, decideEdit, editIdsOf, fetchEditStatuses } from "./editReview";
import { extractDiffSummary, toolJsonDiff, wireMessagesToTimeline, type TimelineItem } from "./timeline";

afterEach(() => {
  vi.unstubAllGlobals();
});

const EDIT_RESULT = JSON.stringify({
  status: "edited",
  path: "game/index.html",
  pending_edit_id: "0123456789abcdef",
  edits_applied: 1,
  diff: "--- a/game/index.html\n+++ b/game/index.html\n@@ -1 +1 @@\n-<h1>old</h1>\n+<h1>new</h1>\n",
});

describe("edit_file results → diff cards", () => {
  it("uses the reported destination even if the result diff is truncated", () => {
    const path = "/my workspace/build/src/main.cpp";
    const output = JSON.stringify({
      status: "edited", path: "src/main.cpp", resolved_path: path,
      diff: "--- old\n+++ new\n-foo\n+bar\n",
    });
    expect(toolJsonDiff(output)?.path).toBe(path);
    expect(toolJsonDiff(output.slice(0, -4))?.path).toBe(path);
  });

  it("reads the escaped diff, the edit id and the path from the JSON result", () => {
    const diff = extractDiffSummary("edit_file", EDIT_RESULT);
    expect(diff).toMatchObject({
      added: 1,
      removed: 1,
      editId: "0123456789abcdef",
      path: "game/index.html",
    });
    expect(diff?.preview[3]).toBe("-<h1>old</h1>");
  });

  it("survives a result truncated in the middle", () => {
    const cut = `${EDIT_RESULT.slice(0, 150)}\n…[900 chars omitted]…\n`;
    const parsed = toolJsonDiff(cut);
    expect(parsed?.editId).toBe("0123456789abcdef");
    expect(parsed?.diff.startsWith("--- a/game/index.html\n")).toBe(true);
  });

  it("is attached to persisted tool results too", () => {
    const items = wireMessagesToTimeline([
      {
        role: "assistant",
        index: 1,
        content: [{ type: "function_call", id: "c1", name: "edit_file", arguments: '{"path":"x"}' }],
      },
      { role: "function", index: 2, content: [{ type: "text", text: EDIT_RESULT }], name: "edit_file", function_call_id: "c1" } as never,
    ]);
    const tool = items.find((i) => i.kind === "tool") as Extract<TimelineItem, { kind: "tool" }>;
    expect(tool.diff?.editId).toBe("0123456789abcdef");
    expect(editIdsOf(items)).toEqual(["0123456789abcdef"]);
  });
});

describe("decisions", () => {
  it("asks for the statuses of the shown ids", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(new Response(JSON.stringify({ edits: { a1b2c3d4: { id: "a1b2c3d4", status: "pending" } } })));
    vi.stubGlobal("fetch", fetchMock);
    const rows = await fetchEditStatuses("http://h", "chat 1", ["a1b2c3d4", "b1b2c3d4"]);
    expect(fetchMock.mock.calls[0]![0]).toBe("http://h/chats/chat%201/edits?ids=a1b2c3d4,b1b2c3d4");
    expect(rows.a1b2c3d4!.status).toBe("pending");
    expect(await fetchEditStatuses("", "c", [])).toEqual({});
  });

  it("explains a refused revert", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({ error: "edit_conflict", message: "page.html changed after this edit" }),
          { status: 409 },
        ),
      ),
    );
    const err = await decideEdit("", "c", "a1b2c3d4", "reject").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(EditDecisionError);
    expect((err as EditDecisionError).code).toBe("edit_conflict");
    expect((err as Error).message).toBe("page.html changed after this edit");
  });

  it("returns the new status", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(new Response(JSON.stringify({ edit: { id: "a1b2c3d4", status: "accepted" } })));
    vi.stubGlobal("fetch", fetchMock);
    await expect(decideEdit("", "c", "a1b2c3d4", "accept")).resolves.toMatchObject({ status: "accepted" });
    expect(fetchMock.mock.calls[0]![0]).toBe("/chats/c/edits/a1b2c3d4/accept");
  });
});
