import assert from "node:assert/strict";
import { test } from "node:test";
import {
    countSessions,
    fenceFor,
    formatFileQuestion,
    formatForwardedMessage,
    formatRelativeTime,
    formatSelectionMessage,
    lastAssistantText,
    selectionLineRange,
    sessionContextValue,
    sessionDescription,
    sortChats,
    statusPresentation,
    truncate,
} from "../format";

test("statusPresentation maps every status to an icon", () => {
    assert.equal(statusPresentation({ status: "running", inbox_unread: 0 }).icon, "sync~spin");
    assert.equal(statusPresentation({ status: "awaiting_approval", inbox_unread: 0 }).icon, "bell-dot");
    assert.equal(statusPresentation({ status: "error", inbox_unread: 0 }).icon, "error");
    assert.equal(statusPresentation({ status: "idle", inbox_unread: 0 }).icon, "comment-discussion");
    const unread = statusPresentation({ status: "idle", inbox_unread: 3 });
    assert.equal(unread.icon, "mail");
    assert.equal(unread.label, "3 unread messages");
    assert.equal(statusPresentation({ status: "idle", inbox_unread: 1 }).label, "1 unread message");
    // Activity wins over unread mail.
    assert.equal(statusPresentation({ status: "running", inbox_unread: 5 }).icon, "sync~spin");
});

test("sessionContextValue drives the menus", () => {
    assert.equal(sessionContextValue("running"), "session.running");
    assert.equal(sessionContextValue("awaiting_approval"), "session.awaiting");
    assert.equal(sessionContextValue("error"), "session.error");
    assert.equal(sessionContextValue("idle"), "session.idle");
    // package.json matches /^session\.(running|awaiting)/ for the Stop action.
    assert.match(sessionContextValue("awaiting_approval"), /^session\.(running|awaiting)/);
    assert.doesNotMatch(sessionContextValue("idle"), /^session\.(running|awaiting)/);
});

test("sessionDescription is mode · last model, with unread first", () => {
    assert.equal(sessionDescription({ mode: "agent", last_model: "qwen3-coder:30b", inbox_unread: 0 }), "agent · qwen3-coder:30b");
    assert.equal(sessionDescription({ mode: "plan", last_model: null, inbox_unread: 0 }), "plan");
    assert.equal(sessionDescription({ mode: "ask", last_model: "m", inbox_unread: 2 }), "✉ 2 · ask · m");
});

test("formatSelectionMessage builds the header and fenced block", () => {
    const text = formatSelectionMessage({
        displayPath: "src/app.ts",
        startLine: 10,
        endLine: 12,
        languageId: "typescript",
        code: "const a = 1;\nconst b = 2;\n\n",
        note: "  Why?  ",
    });
    assert.equal(text, "From src/app.ts:10-12:\n```typescript\nconst a = 1;\nconst b = 2;\n```\n\nWhy?");
});

test("formatSelectionMessage: single line, no note, plaintext", () => {
    const text = formatSelectionMessage({
        displayPath: "notes.txt",
        startLine: 3,
        endLine: 3,
        languageId: "plaintext",
        code: "hello",
    });
    assert.equal(text, "From notes.txt:3:\n```\nhello\n```");
});

test("selectionLineRange is 1-based and ignores a trailing column-0 line", () => {
    assert.deepEqual(selectionLineRange({ line: 9 }, { line: 11, character: 4 }), { startLine: 10, endLine: 12 });
    // Whole lines 10-11 selected with the cursor at the start of line 12.
    assert.deepEqual(selectionLineRange({ line: 9 }, { line: 11, character: 0 }), { startLine: 10, endLine: 11 });
    assert.deepEqual(selectionLineRange({ line: 4 }, { line: 4, character: 0 }), { startLine: 5, endLine: 5 });
});

test("fences grow past backtick runs inside the code", () => {
    assert.equal(fenceFor("no ticks"), "```");
    assert.equal(fenceFor("a ``` b"), "````");
    assert.equal(fenceFor("````` x"), "``````");
    const text = formatSelectionMessage({
        displayPath: "README.md",
        startLine: 1,
        endLine: 3,
        languageId: "markdown",
        code: "```js\nx\n```",
    });
    assert.ok(text.startsWith("From README.md:1-3:\n````markdown\n"));
    assert.ok(text.endsWith("\n````"));
});

test("formatFileQuestion and formatForwardedMessage", () => {
    assert.equal(formatFileQuestion("src/a.ts", " What does it do? "), "About the file `src/a.ts`:\n\nWhat does it do?");
    assert.equal(
        formatForwardedMessage({ fromTitle: "API work", fromChatId: "c1", text: "Done.\n", note: "Please review" }),
        "[Forwarded by the user from session «API work» (c1)]\n\nDone.\n\nPlease review"
    );
    assert.equal(
        formatForwardedMessage({ fromTitle: "T", fromChatId: "c2", text: "x" }),
        "[Forwarded by the user from session «T» (c2)]\n\nx"
    );
});

test("lastAssistantText skips tool-only assistant turns", () => {
    const chat = {
        messages: [
            { role: "user", content: [{ type: "text", text: "hi" }] },
            { role: "assistant", content: [{ type: "text", text: "First answer" }] },
            { role: "user", content: [{ type: "text", text: "more" }] },
            { role: "assistant", content: [{ type: "text", text: "Final " }, { type: "text", text: "answer" }] },
            { role: "assistant", content: [{ type: "function_call" }] },
            { role: "function", content: [{ type: "text", text: "tool output" }] },
        ],
    };
    assert.equal(lastAssistantText(chat), "Final \nanswer");
    assert.equal(lastAssistantText({ messages: [] }), undefined);
    assert.equal(lastAssistantText({ messages: [{ role: "user", content: [{ type: "text", text: "x" }] }] }), undefined);
});

test("formatRelativeTime", () => {
    const now = Date.parse("2026-10-09T12:00:00Z");
    assert.equal(formatRelativeTime("2026-10-09T11:59:50Z", now), "just now");
    assert.equal(formatRelativeTime("2026-10-09T11:55:00Z", now), "5 min ago");
    assert.equal(formatRelativeTime("2026-10-09T09:00:00Z", now), "3 h ago");
    assert.equal(formatRelativeTime("2026-10-07T12:00:00Z", now), "2 d ago");
    assert.equal(formatRelativeTime("2026-01-01T00:00:00Z", now), "2026-01-01");
    assert.equal(formatRelativeTime("garbage", now), "");
});

test("sortChats: newest first, bad dates last, stable", () => {
    const sorted = sortChats([
        { id: "a", updated_at: "2026-01-01T00:00:00Z" },
        { id: "b", updated_at: "" },
        { id: "c", updated_at: "2026-05-01T00:00:00Z" },
        { id: "d", updated_at: "2026-01-01T00:00:00Z" },
    ]);
    assert.deepEqual(sorted.map((c) => c.id), ["c", "a", "d", "b"]);
});

test("countSessions", () => {
    assert.deepEqual(countSessions(["running", "idle", "running", "awaiting_approval", "error"], [1, 0, 2]), {
        running: 2,
        awaiting: 1,
        error: 1,
        unread: 3,
    });
});

test("truncate flattens whitespace", () => {
    assert.equal(truncate("a\n\n b   c", 10), "a b c");
    assert.equal(truncate("abcdefghijkl", 5), "abcd…");
});
