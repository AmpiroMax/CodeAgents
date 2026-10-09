import assert from "node:assert/strict";
import { test } from "node:test";
import { NdjsonParseError, NdjsonReader } from "../ndjson";

test("parses several lines from one chunk", () => {
    const r = new NdjsonReader();
    assert.deepEqual(r.push('{"a":1}\n{"b":2}\n'), [{ a: 1 }, { b: 2 }]);
    assert.equal(r.pending, 0);
});

test("joins a line split across chunks", () => {
    const r = new NdjsonReader();
    assert.deepEqual(r.push('{"type":"ses'), []);
    assert.deepEqual(r.push('sion_status","status":"run'), []);
    assert.deepEqual(r.push('ning"}\n{"type":"pi'), [{ type: "session_status", status: "running" }]);
    assert.deepEqual(r.push('ng"}\n'), [{ type: "ping" }]);
});

test("handles a multi-byte UTF-8 character split between chunks", () => {
    const r = new NdjsonReader();
    const bytes = Buffer.from('{"title":"Привет 👋"}\n', "utf8");
    // Cut inside the 4-byte emoji and inside a 2-byte Cyrillic letter.
    const emojiAt = bytes.indexOf(Buffer.from("👋", "utf8"));
    const prefix = Buffer.byteLength('{"title":"', "utf8"); // 10; "П" occupies bytes 10-11
    const cuts = [prefix + 1, emojiAt + 2];
    const out: unknown[] = [];
    let prev = 0;
    for (const c of cuts) {
        out.push(...r.push(bytes.subarray(prev, c)));
        prev = c;
    }
    out.push(...r.push(bytes.subarray(prev)));
    assert.deepEqual(out, [{ title: "Привет 👋" }]);
});

test("feeds byte by byte", () => {
    const r = new NdjsonReader();
    const bytes = Buffer.from('{"x":"ü"}\n{"y":[1,2]}\n', "utf8");
    const out: unknown[] = [];
    for (let i = 0; i < bytes.length; i++) {
        out.push(...r.push(bytes.subarray(i, i + 1)));
    }
    assert.deepEqual(out, [{ x: "ü" }, { y: [1, 2] }]);
});

test("accepts CRLF and skips blank lines", () => {
    const r = new NdjsonReader();
    assert.deepEqual(r.push('{"a":1}\r\n\r\n   \n{"b":2}\r\n'), [{ a: 1 }, { b: 2 }]);
});

test("reports and skips invalid lines without stopping", () => {
    const errors: NdjsonParseError[] = [];
    const r = new NdjsonReader((e) => errors.push(e));
    assert.deepEqual(r.push('{"ok":1}\nnot json\n{"ok":2}\n'), [{ ok: 1 }, { ok: 2 }]);
    assert.equal(errors.length, 1);
    assert.equal(errors[0]?.line, "not json");
});

test("flush returns a final line without trailing newline", () => {
    const r = new NdjsonReader();
    assert.deepEqual(r.push('{"a":1}\n{"b"'), [{ a: 1 }]);
    assert.deepEqual(r.push(":2}"), []);
    assert.deepEqual(r.flush(), [{ b: 2 }]);
    assert.deepEqual(r.flush(), []);
});

test("drops an over-long unterminated line", () => {
    const errors: NdjsonParseError[] = [];
    const r = new NdjsonReader((e) => errors.push(e), 16);
    assert.deepEqual(r.push('{"long":"aaaaaaaaaaaaaaaaaaaa'), []);
    assert.equal(errors.length, 1);
    assert.equal(r.pending, 0);
    assert.deepEqual(r.push('{"a":1}\n'), [{ a: 1 }]);
});

test("accepts string chunks", () => {
    const r = new NdjsonReader();
    assert.deepEqual(r.push('{"a":"b"}\n'), [{ a: "b" }]);
});
