import assert from "node:assert/strict";
import { test } from "node:test";
import {
    ApiError,
    CHAT_MODES,
    normalizeMode,
    CodeAgentsClient,
    joinUrl,
    normalizeChatRecord,
    normalizeChatSummary,
    normalizeProject,
    parseSessionEvent,
} from "../api";

test("joinUrl keeps base path prefixes and queries", () => {
    assert.equal(joinUrl("http://127.0.0.1:8765", "/health").href, "http://127.0.0.1:8765/health");
    assert.equal(joinUrl("http://127.0.0.1:8765/", "/projects").href, "http://127.0.0.1:8765/projects");
    assert.equal(joinUrl("https://host/api/", "/chats?project_id=none").href, "https://host/api/chats?project_id=none");
    assert.equal(joinUrl(" http://h:1/x ", "sessions/stream").href, "http://h:1/x/sessions/stream");
});

test("client.url uses the live base URL getter", () => {
    let base = "http://127.0.0.1:8765";
    const c = new CodeAgentsClient(() => base);
    assert.equal(c.url("/health").href, "http://127.0.0.1:8765/health");
    base = "http://localhost:9000/";
    assert.equal(c.baseUrl, "http://localhost:9000");
    assert.equal(c.url("/projects/p%201/chats").pathname, "/projects/p%201/chats");
});

test("normalizeChatSummary fills defaults and rejects garbage", () => {
    assert.deepEqual(normalizeChatSummary({ id: "c1" }), {
        id: "c1",
        project_id: null,
        title: "Untitled session",
        updated_at: "",
        status: "idle",
        mode: "agent",
        last_model: null,
        inbox_unread: 0,
    });
    const full = normalizeChatSummary({
        id: "c2",
        project_id: "p",
        title: "Fix bug",
        updated_at: "2026-10-09T10:00:00Z",
        status: "awaiting_approval",
        mode: "plan",
        last_model: "qwen",
        inbox_unread: 2,
    });
    assert.equal(full?.status, "awaiting_approval");
    assert.equal(full?.mode, "plan");
    assert.equal(full?.inbox_unread, 2);
    assert.equal(normalizeChatSummary({ id: "c3", status: "weird", mode: "general", inbox_unread: -4 })?.status, "idle");
    assert.equal(normalizeChatSummary({ id: "c3", mode: "general" })?.mode, "agent");
    assert.equal(normalizeChatSummary(null), undefined);
    assert.equal(normalizeChatSummary({ id: "" }), undefined);
    assert.equal(normalizeChatSummary([1]), undefined);
});

test("normalizeProject derives a name from the root", () => {
    assert.deepEqual(normalizeProject({ id: "p1", root: "/Users/me/code/app/" }), {
        id: "p1",
        name: "app",
        root: "/Users/me/code/app/",
        created_at: "",
        updated_at: "",
    });
    assert.equal(normalizeProject({ id: "p1", root: "/x", name: "Custom" })?.name, "Custom");
    assert.equal(normalizeProject({ id: "p1" }), undefined);
});

test("normalizeChatRecord keeps roles and text parts", () => {
    const rec = normalizeChatRecord({
        id: "c",
        messages: [
            { role: "user", content: [{ type: "text", text: "hi", trainable: false }] },
            { role: "assistant", content: "plain string" },
            { nope: true },
        ],
        meta: { title: "t" },
    });
    assert.deepEqual(rec, {
        id: "c",
        messages: [
            { role: "user", content: [{ type: "text", text: "hi" }] },
            { role: "assistant", content: [{ type: "text", text: "plain string" }] },
        ],
        meta: { title: "t" },
    });
});

test("parseSessionEvent understands every contract event", () => {
    assert.deepEqual(parseSessionEvent({ type: "ping" }), { type: "ping" });
    assert.deepEqual(parseSessionEvent({ type: "session_status", chat_id: "c", project_id: "p", status: "running" }), {
        type: "session_status",
        chat_id: "c",
        project_id: "p",
        status: "running",
    });
    assert.deepEqual(parseSessionEvent({ type: "inbox", chat_id: "t", from_chat_id: "f", preview: "hello" }), {
        type: "inbox",
        chat_id: "t",
        from_chat_id: "f",
        preview: "hello",
    });
    assert.deepEqual(parseSessionEvent({ type: "chat_updated", chat_id: "c", project_id: null, title: "New" }), {
        type: "chat_updated",
        chat_id: "c",
        project_id: null,
        title: "New",
    });
    assert.equal(parseSessionEvent({ type: "session_status" }), undefined);
    assert.equal(parseSessionEvent({ type: "future_event", chat_id: "c" }), undefined);
    assert.equal(parseSessionEvent("ping"), undefined);
});

test("ApiError flags", () => {
    assert.equal(new ApiError("x", 409).isBusy, true);
    assert.equal(new ApiError("x", 0, undefined, "ECONNREFUSED").isNetwork, true);
    assert.equal(new ApiError("x", 404).isNotFound, true);
    assert.equal(new ApiError("x", 500).isBusy, false);
});


test("picker and legacy sessions use the three chat modes", () => {
    assert.deepEqual(CHAT_MODES, ["ask", "agent", "plan"]);
    for (const [stored, expected] of Object.entries({
        quick: "ask", research: "ask", general: "agent", maintain: "agent", custom: "agent",
        ask: "ask", agent: "agent", plan: "plan",
    })) {
        assert.equal(normalizeMode(stored), expected);
        assert.equal(normalizeChatSummary({ id: "c", mode: stored })?.mode, expected);
        const rec = normalizeChatRecord({ id: "c", meta: { mode: stored }, messages: [{ role: "user", content: "kept" }] });
        assert.equal(rec?.meta.mode, expected);
        assert.deepEqual(rec?.messages[0]?.content, [{ type: "text", text: "kept" }]);
    }
});
