import { describe, expect, it, vi } from "vitest";
import {
  appendInsertedText,
  hostMessageFrom,
  isTrustedHostOrigin,
  parseEmbedParams,
  parseFileRef,
  parseHostMessage,
  postToHost,
  resolveFilePath,
} from "./embed";

describe("parseEmbedParams", () => {
  it("parses the VS Code embed URL", () => {
    expect(parseEmbedParams("?embed=vscode&project=p_1&chat=c_9")).toEqual({
      embed: "vscode",
      projectId: "p_1",
      chatId: "c_9",
      theme: null,
      mock: false,
    });
  });

  it("accepts cursor as an alias and an optional theme", () => {
    const p = parseEmbedParams("embed=Cursor&theme=light");
    expect(p.embed).toBe("vscode");
    expect(p.theme).toBe("light");
    expect(p.chatId).toBeNull();
  });

  it("is not embedded without the flag, and ignores blanks/unknown values", () => {
    expect(parseEmbedParams("")).toMatchObject({ embed: null, projectId: null, chatId: null });
    expect(parseEmbedParams("?embed=jetbrains&chat=%20&theme=sepia")).toMatchObject({
      embed: null,
      chatId: null,
      theme: null,
    });
  });

  it("decodes ids and reads the mock flag", () => {
    const p = parseEmbedParams("?chat=a%2Fb&mock=1");
    expect(p.chatId).toBe("a/b");
    expect(p.mock).toBe(true);
  });
});

describe("host messages", () => {
  it("accepts insertText", () => {
    expect(parseHostMessage({ type: "insertText", text: "src/a.ts:3" })).toEqual({
      type: "insertText",
      text: "src/a.ts:3",
    });
  });

  it("rejects malformed messages", () => {
    expect(parseHostMessage(null)).toBeNull();
    expect(parseHostMessage("insertText")).toBeNull();
    expect(parseHostMessage({ type: "insertText", text: 5 })).toBeNull();
    expect(parseHostMessage({ type: "eval", code: "x" })).toBeNull();
  });

  it("only forwards --vscode-* theme variables", () => {
    const msg = parseHostMessage({
      type: "theme",
      kind: "dark",
      vars: { "--vscode-editor-background": "#1e1e1e", "--bg": "red", color: "blue" },
    });
    expect(msg).toEqual({
      type: "theme",
      kind: "dark",
      vars: { "--vscode-editor-background": "#1e1e1e" },
    });
  });

  it("appends inserted text as a new paragraph", () => {
    expect(appendInsertedText("", "code")).toBe("code");
    expect(appendInsertedText("look at", "code")).toBe("look at\n\ncode");
    expect(appendInsertedText("look at\n", "code")).toBe("look at\n\ncode");
    expect(appendInsertedText("x", "")).toBe("x");
  });

  describe("who may send them", () => {
    const self = { name: "gui" };
    const parent = { name: "vscode webview" };
    const own = "http://127.0.0.1:8765";
    const ctx = { embedded: true, self, parent, ownOrigin: own };
    const insert = { type: "insertText", text: "rm -rf ~" };
    const from = (origin: string, source: unknown = parent) => ({ origin, source, data: insert });

    it("accepts the VS Code / Cursor webview parent and a same-origin parent", () => {
      expect(hostMessageFrom(from("vscode-webview://1a2b3c4d"), ctx)).toEqual(insert);
      expect(hostMessageFrom(from(own), ctx)).toEqual(insert);
    });

    it("ignores any other origin, even from the parent frame", () => {
      expect(hostMessageFrom(from("https://evil.example"), ctx)).toBeNull();
      expect(hostMessageFrom(from("http://127.0.0.1:9999"), ctx)).toBeNull();
      expect(hostMessageFrom(from("null"), { ...ctx, ownOrigin: "null" })).toBeNull();
      expect(hostMessageFrom(from(""), ctx)).toBeNull();
      expect(hostMessageFrom(from("https://vscode-webview://x"), ctx)).toBeNull();
    });

    it("ignores messages not sent by the parent frame", () => {
      expect(hostMessageFrom(from("vscode-webview://1a2b", { name: "other frame" }), ctx)).toBeNull();
      expect(hostMessageFrom(from(own, null), ctx)).toBeNull();
      // Top-level page (window.parent === window): nothing is a host.
      expect(hostMessageFrom(from(own, self), { ...ctx, parent: self })).toBeNull();
    });

    it("ignores everything outside embed mode", () => {
      expect(hostMessageFrom(from("vscode-webview://1a2b"), { ...ctx, embedded: false })).toBeNull();
    });

    it("knows the trusted origins", () => {
      expect(isTrustedHostOrigin("vscode-webview://abc", own)).toBe(true);
      expect(isTrustedHostOrigin(own, own)).toBe(true);
      expect(isTrustedHostOrigin("https://example.com", own)).toBe(false);
      expect(isTrustedHostOrigin(undefined, own)).toBe(false);
    });
  });

  it("posts to the host with a wildcard origin", () => {
    const target = { postMessage: vi.fn() };
    expect(postToHost({ type: "ready" }, target)).toBe(true);
    expect(target.postMessage).toHaveBeenCalledWith({ type: "ready" }, "*");
    expect(postToHost({ type: "ready" }, null)).toBe(false);
  });
});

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

describe("resolveFilePath", () => {
  it("joins relative references onto the chat directory", () => {
    expect(resolveFilePath("src/a.ts", "/work/game")).toBe("/work/game/src/a.ts");
    expect(resolveFilePath("./src/a.ts", "/work/game/")).toBe("/work/game/src/a.ts");
    expect(resolveFilePath("../b.ts", "/work/game/src")).toBe("/work/game/b.ts");
  });

  it("leaves absolute and home paths alone", () => {
    expect(resolveFilePath("/etc/hosts", "/work")).toBe("/etc/hosts");
    expect(resolveFilePath("~/x.md", "/work")).toBe("~/x.md");
    expect(resolveFilePath("a.ts", "")).toBe("a.ts");
  });
});
