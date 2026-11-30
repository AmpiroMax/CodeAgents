import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { applyRunEvent, initialRunState, type ChatRunState } from "../lib/runState";
import type { RunEvent } from "../lib/sessionsApi";
import { EditReviewContext } from "../hooks/useEditReview";
import { appendStreamRow, wireMessagesToTimeline } from "../lib/timeline";
import { ChatTimeline } from "./ChatTimeline";

function renderTimeline({ items }: ChatRunState, onOpenFile?: () => void) {
  return renderToStaticMarkup(
    createElement(ChatTimeline, { items, onApproveTool: vi.fn(), onRejectTool: vi.fn(), onOpenFile }),
  );
}

describe("streamed tool arguments", () => {
  it.each(["shell", "custom_lookup", "write_file"])("shows the latest unfinished line for %s", (name) => {
    const started = applyRunEvent(initialRunState("test"), { type: "tool_call_start", name, index: 0 }, 1000);
    const delta = (delta: string) => ({ type: "tool_call_delta", name, index: 0, delta });
    const prefix = applyRunEvent(started, delta('{"query":"' + "x".repeat(6500)), 2000);
    const live = applyRunEvent(prefix, delta("  latest fragment"), 3000);
    const html = renderTimeline(live);
    expect(html).toMatch(/<pre[^>]*>x+  latest fragment<\/pre>/);
    expect(html).not.toContain("x".repeat(6001));
  });

  it("keeps interleaved fragments, late names and elapsed time on their original card", () => {
    const events: RunEvent[] = [
      { type: "tool_call_start", index: 0, name: "" },
      { type: "tool_call_start", index: 1, name: "shell" },
      { type: "tool_call_delta", index: 0, name: "shell", delta: '{"cmd":"a' },
      { type: "tool_call_delta", index: 1, name: "", delta: '{"cmd":"b' },
      { type: "tool_call_delta", index: 0, delta: 'bc"}' },
      { type: "tool_call", name: "shell", _id: "first", arguments: '{"cmd":"abc"}' },
      { type: "tool_result", name: "shell", _id: "first", result: "ok" },
    ];
    const state = events.reduce((s, e, i) => applyRunEvent(s, e, 1000 * (i + 1)), initialRunState("test"));
    expect(state.items).toMatchObject([
      { startedAt: 1000, completedAt: 7000, name: "shell", deltas: '{"cmd":"abc"}', status: "done" },
      { startedAt: 2000, name: "shell", deltas: '{"cmd":"b', status: "running" },
    ]);
    expect(renderTimeline(state)).toContain("done · 6s");
  });

  it("switches from a partial Qwen call to the validated JSON on the same card", () => {
    const delta = { type: "tool_call_delta", index: 1, name: "edit_file", delta: "\n<parameter=new_text>\n  pending" };
    const live = applyRunEvent(initialRunState("test"), delta, 1000);
    expect(renderTimeline(live)).toMatch(/<pre[^>]*>  pending<\/pre>/);
    const args = '{"path":"a.cpp","new_text":"final"}';
    const running = applyRunEvent(live, { type: "tool_call", name: "edit_file", arguments: args }, 2000);
    expect(running.items).toMatchObject([{ id: live.items[0].id, args, startedAt: 1000 }]);
    const html = renderTimeline(running);
    expect(html).toContain("final");
    expect(html).not.toContain("pending");
    expect(html).not.toContain("Генерация вызова");
  });
});

describe("live command card", () => {
  it("shows only received command text and replaces it with confirmed arguments", () => {
    const delta = (delta: string) => ({ type: "tool_call_delta", name: "bash", index: 0, delta });
    const prefix = applyRunEvent(initialRunState("test"), delta('{"command":"cat <<EOF\\n'), 1000);
    const prefixHtml = renderTimeline(prefix);
    expect(prefixHtml).toContain('aria-label="Команда оболочки"');
    expect(prefixHtml).toContain("cat &lt;&lt;EOF\n</pre>");
    const live = applyRunEvent(prefix, delta('  echo \\"hi\\"\\nEOF'), 2000);
    expect(renderTimeline(live)).toContain("cat &lt;&lt;EOF\n  echo &quot;hi&quot;\nEOF</pre>");
    const args = JSON.stringify({ command: "echo confirmed" });
    const confirmed = applyRunEvent(live, { type: "tool_call", name: "bash", arguments: args }, 3000);
    expect(confirmed.items).toMatchObject([{ id: prefix.items[0].id, args }]);
    expect(renderTimeline(confirmed)).toContain("echo confirmed");
    expect(renderTimeline(confirmed)).not.toContain("EOF");
  });

  it("renders a buffered call directly when there were no deltas", () => {
    const state = applyRunEvent(initialRunState("test"), {
      type: "tool_call", name: "custom", arguments: '{"query":"all at once"}',
    }, 1000);
    const html = renderTimeline(state);
    expect(html).toContain("all at once");
    expect(html).not.toContain("tool-live-source");
  });
});

describe("write targets", () => {
  it("links to the reported path and leaves drafts unlinked", () => {
    const path = "src/main.cpp";
    const actual = "/my workspace/build/src/main.cpp";
    const started = applyRunEvent(initialRunState("test"), {
      type: "tool_call", name: "write_file", _id: "write", arguments: JSON.stringify({ path }),
    }, 1000);
    const finish = (result: object) => applyRunEvent(started, {
      type: "tool_result", name: "write_file", _id: "write", result: JSON.stringify(result),
    }, 2000);
    expect(renderTimeline(finish({ status: "created", path, resolved_path: actual }), vi.fn()))
      .toContain(`title="Open ${actual} in the editor"`);
    const draft = renderTimeline(finish({ status: "target_selection_required", path, draft_id: "draft" }), vi.fn());
    expect(draft).toContain("Выбор файла");
    expect(draft).not.toContain('class="file-ref"');
  });
});


it.each([false, true])("renders an edit diff with review ticket present = %s", (ticket) => {
  const editId = "0123456789abcdef";
  const events: RunEvent[] = [
    { type: "tool_call", name: "edit_file", _id: "edit", arguments: '{"path":"main.ts"}' },
    {
      type: "tool_result",
      name: "edit_file",
      _id: "edit",
      result: JSON.stringify({
        status: "edited",
        path: "main.ts",
        diff: "--- a/main.ts\n+++ b/main.ts\n@@ -1 +1 @@\n-old\n+new\n",
        ...(ticket ? { pending_edit_id: editId } : {}),
      }),
    },
  ];
  const state = events.reduce((current, event) => applyRunEvent(current, event), initialRunState("test"));
  const html = renderToStaticMarkup(
    createElement(EditReviewContext.Provider, {
      value: { statuses: { [editId]: { id: editId, status: "pending" } }, busy: new Set<string>(), errors: {}, decide: vi.fn() },
    }, createElement(ChatTimeline, { items: state.items, onApproveTool: vi.fn(), onRejectTool: vi.fn() })),
  );
  expect(html).toContain('class="diff-del">-old');
  expect(html).toContain('class="diff-add">+new');
  expect(html.includes(">Accept</button>")).toBe(ticket);
  expect(html.includes(">Reject</button>")).toBe(ticket);
});

describe("workspace images in chat Markdown", () => {
  const fetchWorkspaceImage = vi.fn();
  const render = (items: ChatRunState["items"]) => renderToStaticMarkup(createElement(ChatTimeline, {
    items, onApproveTool: vi.fn(), onRejectTool: vi.fn(), fetchWorkspaceImage,
  }));
  const live = (content: string) => appendStreamRow([], { type: "delta", content });

  it("turns a standard image link into a preview button as soon as the stream completes the link", () => {
    const partial = live("[caption](path.png");
    expect(render(partial)).not.toContain("workspace-image-link");
    const html = render(appendStreamRow(partial, { type: "delta", content: ")" }));
    expect(html).toContain('<button class="file-ref workspace-image-link" type="button">caption</button>');
    expect(html).not.toContain('href="path.png"');
    expect(fetchWorkspaceImage).not.toHaveBeenCalled();
  });

  it.each([
    "![Отчёт](./снимки/мой график.png) [Увеличить](/workspace/мой график.PNG)",
    "![Отчёт](<./снимки/мой график.png>) [Увеличить](</workspace/мой график.PNG>)",
    "![Отчёт](./снимки/мой%20график.png) [Увеличить](/workspace/мой%20график.PNG)",
  ])("renders live and saved Markdown with spaces and Cyrillic: %s", (text) => {
    const saved = wireMessagesToTimeline([{ role: "assistant", index: 0, content: [{ type: "text", text }] }]);
    for (const items of [live(text), saved]) {
      const html = render(items);
      expect(html).toContain('role="status">Отчёт · Loading image…');
      expect(html).toContain('type="button">Увеличить</button>');
      expect(html).not.toMatch(/(?:src|href)="[^"]*график/);
    }
  });

  it("preserves code, external links and unsupported image link extensions", () => {
    const html = render(live(
      '`![example](a b.png)` [remote](https://example.com/a.png) [avif](a.avif) [bmp](a.bmp)',
    ));
    expect(html).toContain("<code>![example](a b.png)</code>");
    expect(html).toContain('href="https://example.com/a.png"');
    expect(html).toContain('href="a.avif"');
    expect(html).toContain('href="a.bmp"');
    expect(html).not.toContain("workspace-image-link");
  });
});
