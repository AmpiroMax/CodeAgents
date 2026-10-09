import assert from "node:assert/strict";
import * as path from "node:path";
import { test } from "node:test";
import { displayPath, isInside, resolveFilePath, resolveOpenFileRequest, splitLineSuffix } from "../paths";

const posix = { pathApi: path.posix, home: "/home/me" };
const win = { pathApi: path.win32, home: "C:\\Users\\me" };

test("splitLineSuffix understands common location suffixes", () => {
    assert.deepEqual(splitLineSuffix("src/a.ts:12"), { path: "src/a.ts", line: 12 });
    assert.deepEqual(splitLineSuffix("src/a.ts:12:4"), { path: "src/a.ts", line: 12, column: 4 });
    assert.deepEqual(splitLineSuffix("src/a.ts#L7"), { path: "src/a.ts", line: 7 });
    assert.deepEqual(splitLineSuffix("src/a.ts#L7-L9"), { path: "src/a.ts", line: 7 });
    assert.deepEqual(splitLineSuffix("src/a.ts(3,9)"), { path: "src/a.ts", line: 3, column: 9 });
    assert.deepEqual(splitLineSuffix("src/a.ts"), { path: "src/a.ts" });
    assert.deepEqual(splitLineSuffix("C:\\x\\a.ts"), { path: "C:\\x\\a.ts" });
    assert.deepEqual(splitLineSuffix("C:\\x\\a.ts:5"), { path: "C:\\x\\a.ts", line: 5 });
    assert.deepEqual(splitLineSuffix("a.ts:0"), { path: "a.ts" });
});

test("resolveFilePath: relative paths resolve against the project root", () => {
    assert.equal(resolveFilePath("src/a.ts", "/repo", posix), "/repo/src/a.ts");
    assert.equal(resolveFilePath("./src/../lib/b.py", "/repo", posix), "/repo/lib/b.py");
    assert.equal(resolveFilePath("  src/a.ts  ", "/repo", posix), "/repo/src/a.ts");
});

test("resolveFilePath: absolute paths, ~ and file:// URLs", () => {
    assert.equal(resolveFilePath("/etc//hosts", "/repo", posix), "/etc/hosts");
    assert.equal(resolveFilePath("~/notes.md", "/repo", posix), "/home/me/notes.md");
    assert.equal(resolveFilePath("file:///repo/My%20File.ts", undefined, posix), "/repo/My File.ts");
});

test("resolveFilePath: relative without root or empty → undefined", () => {
    assert.equal(resolveFilePath("src/a.ts", undefined, posix), undefined);
    assert.equal(resolveFilePath("   ", "/repo", posix), undefined);
});

test("resolveFilePath on Windows", () => {
    assert.equal(resolveFilePath("src\\a.ts", "C:\\repo", win), "C:\\repo\\src\\a.ts");
    assert.equal(resolveFilePath("src/a.ts", "C:\\repo", win), "C:\\repo\\src\\a.ts");
    assert.equal(resolveFilePath("D:\\other\\x.ts", "C:\\repo", win), "D:\\other\\x.ts");
    assert.equal(resolveFilePath("file:///C:/repo/a.ts", undefined, win), "C:\\repo\\a.ts");
});

test("resolveOpenFileRequest: explicit line wins over a suffix", () => {
    assert.deepEqual(resolveOpenFileRequest({ path: "src/a.ts", line: 42 }, "/repo", posix), {
        path: "/repo/src/a.ts",
        line: 42,
    });
    assert.deepEqual(resolveOpenFileRequest({ path: "src/a.ts:10:2" }, "/repo", posix), {
        path: "/repo/src/a.ts",
        line: 10,
        column: 2,
    });
    assert.deepEqual(resolveOpenFileRequest({ path: "src/a.ts", line: "7" }, "/repo", posix), {
        path: "/repo/src/a.ts",
        line: 7,
    });
    assert.deepEqual(resolveOpenFileRequest({ path: "src/a.ts", line: -3 }, "/repo", posix), {
        path: "/repo/src/a.ts",
    });
});

test("resolveOpenFileRequest rejects bad input", () => {
    assert.equal(resolveOpenFileRequest({ path: 42 }, "/repo", posix), undefined);
    assert.equal(resolveOpenFileRequest({}, "/repo", posix), undefined);
    assert.equal(resolveOpenFileRequest({ path: "rel.ts" }, undefined, posix), undefined);
});

test("isInside does not confuse sibling prefixes", () => {
    assert.equal(isInside("/a/b/c.ts", "/a/b", path.posix), true);
    assert.equal(isInside("/a/b", "/a/b", path.posix), true);
    assert.equal(isInside("/a/bc/d.ts", "/a/b", path.posix), false);
    assert.equal(isInside("/x/y", "/a/b", path.posix), false);
});

test("displayPath is project-relative with forward slashes", () => {
    assert.equal(displayPath("/repo/src/a.ts", "/repo", path.posix), "src/a.ts");
    assert.equal(displayPath("/elsewhere/a.ts", "/repo", path.posix), "/elsewhere/a.ts");
    assert.equal(displayPath("/repo/a.ts", undefined, path.posix), "/repo/a.ts");
    assert.equal(displayPath("C:\\repo\\src\\a.ts", "C:\\repo", path.win32), "src/a.ts");
});
