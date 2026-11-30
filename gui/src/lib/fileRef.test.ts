import { describe, expect, it } from "vitest";
import { parseFileRef } from "./fileRef";

describe("parseFileRef", () => {
  it.each([
    ["src/App.tsx", { path: "src/App.tsx" }],
    ["src/App.tsx:42", { path: "src/App.tsx", line: 42 }],
    ["src/App.tsx:42:7", { path: "src/App.tsx", line: 42 }],
    ["/abs/path/main.py:3", { path: "/abs/path/main.py", line: 3 }],
    ["./notes/todo.md", { path: "./notes/todo.md" }],
    ["README.md", { path: "README.md" }],
    ["paper.pdf", { path: "paper.pdf" }],
    ["Makefile", { path: "Makefile" }],
    ["lib/util.foo:10", { path: "lib/util.foo", line: 10 }],
    ["docs/guide.md#L12", { path: "docs/guide.md", line: 12 }],
    ["file:///Users/me/a%20b/x.ts", { path: "/Users/me/a b/x.ts" }],
    ["file:///Users/me/x.ts", { path: "/Users/me/x.ts" }],
  ])("%s", (input, expected) => {
    expect(parseFileRef(input)).toEqual(expected);
  });

  it.each(["https://arxiv.org/abs/1706.03762", "example.com", "v1.2", "e.g.", "hello world", "npm run dev", "src/", "", "x".repeat(500)])(
    "rejects %s",
    (input) => {
      expect(parseFileRef(input)).toBeNull();
    },
  );
});
