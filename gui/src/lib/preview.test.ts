import { afterEach, describe, expect, it, vi } from "vitest";
import { PREVIEW_SANDBOX, PreviewError, fetchPreview, frameSrc, lastWrittenHtml } from "./preview";
import type { TimelineItem } from "./timeline";

afterEach(() => {
  vi.unstubAllGlobals();
});

function tool(name: string, args: unknown, status: "done" | "error" = "done", output = ""): TimelineItem {
  return {
    id: `${name}-${Math.random()}`,
    kind: "tool",
    name,
    status,
    args: JSON.stringify(args),
    output,
    deltas: "",
    startedAt: 0,
  };
}

describe("preview", () => {
  it("never lets the frame share the GUI's origin", () => {
    expect(PREVIEW_SANDBOX).toContain("allow-scripts");
    expect(PREVIEW_SANDBOX).not.toContain("allow-same-origin");
  });

  it("busts the cache with the stamp", () => {
    expect(frameSrc("http://h", { root: "/r", path: "a.html", url: "/preview/t/a.html", stamp: 12.5 })).toBe(
      "http://h/preview/t/a.html?v=12500",
    );
    expect(frameSrc("", { root: "/r", path: null, url: null, stamp: null })).toBeNull();
  });

  it("offers the newest HTML page the agent wrote", () => {
    const items = [
      tool("write_file", { path: "game/index.html" }),
      tool("write_file", { path: "game/app.js" }),
      tool("edit_file", { path: "docs/report.html" }, "error"),
      tool("read_file", { path: "other.html" }),
    ];
    expect(lastWrittenHtml(items)).toBe("game/index.html");
    expect(lastWrittenHtml([...items, tool("create_file", { path: "b.HTM" })])).toBe("b.HTM");
    expect(lastWrittenHtml([])).toBeNull();
  });

  it("uses the reported write destination and skips unselected drafts", () => {
    const args = { path: "src/index.html" };
    const written = tool("write_file", args, "done", JSON.stringify({
      status: "created", path: args.path, resolved_path: "/workspace/build/src/index.html",
    }));
    const draft = tool("write_file", { path: "other.html" }, "done", JSON.stringify({
      status: "target_selection_required", path: "other.html", draft_id: "draft",
    }));
    expect(lastWrittenHtml([written, draft])).toBe("/workspace/build/src/index.html");
    expect(lastWrittenHtml([draft])).toBeNull();
  });

  it("asks for a page and the candidate list", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ root: "/r", path: "a.html", url: "/preview/t/a.html", stamp: 1 })))
      .mockResolvedValueOnce(new Response(JSON.stringify({ error: "not_found", message: "x is not a file" }), { status: 404 }));
    vi.stubGlobal("fetch", fetchMock);
    await fetchPreview("", "c 1", { path: "game/index.html", list: true });
    expect(fetchMock.mock.calls[0]![0]).toBe("/chats/c%201/preview?path=game%2Findex.html&list=1");
    const err = await fetchPreview("", "c", { path: "x" }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(PreviewError);
    expect((err as PreviewError).status).toBe(404);
  });
});
