import { describe, expect, it } from "vitest";
import { authFetch, isApiRequest, pickToken, withTokenParam } from "./auth";

describe("pickToken", () => {
  it("prefers the server meta tag, then ?token=, then storage, then env", () => {
    expect(pickToken({ meta: "m", query: "q", stored: "s", env: "e" })).toBe("m");
    expect(pickToken({ meta: " ", query: "q", stored: "s" })).toBe("q");
    expect(pickToken({ stored: "s", env: "e" })).toBe("s");
    expect(pickToken({ env: "e" })).toBe("e");
    expect(pickToken({})).toBeNull();
  });
});

describe("isApiRequest", () => {
  const origin = "http://127.0.0.1:8765";
  it("same-origin GUI: relative and same-origin URLs", () => {
    expect(isApiRequest("/chats", "", origin)).toBe(true);
    expect(isApiRequest("http://127.0.0.1:8765/chats", "", origin)).toBe(true);
    expect(isApiRequest("//evil.example/x", "", origin)).toBe(false);
    expect(isApiRequest("https://evil.example/chats", "", origin)).toBe(false);
  });
  it("explicit base (Vite dev server)", () => {
    const base = "http://127.0.0.1:8765";
    expect(isApiRequest(`${base}/chats`, base, "http://localhost:5173")).toBe(true);
    expect(isApiRequest("http://127.0.0.1:87650/x", base, "http://localhost:5173")).toBe(false);
    expect(isApiRequest("https://cdn.example/x.js", base, "http://localhost:5173")).toBe(false);
  });
});

describe("withTokenParam", () => {
  it("adds the token as a query parameter, keeping the hash", () => {
    expect(withTokenParam("/chats/a/attachments/b", "t k")).toBe(
      "/chats/a/attachments/b?token=t%20k",
    );
    expect(withTokenParam("/x?format=wav#t", "tok")).toBe("/x?format=wav&token=tok#t");
    expect(withTokenParam("/x", null)).toBe("/x");
  });
});

describe("authFetch", () => {
  const origin = "http://127.0.0.1:8765";
  type Call = { input: RequestInfo | URL; init?: RequestInit };
  const recorder = () => {
    const calls: Call[] = [];
    const inner = (async (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push({ input, init });
      return new Response("{}");
    }) as typeof fetch;
    return { calls, inner };
  };

  it("adds the bearer header to API requests only", async () => {
    const { calls, inner } = recorder();
    const f = authFetch(inner, "", "tok", origin);
    await f("/chats", { method: "POST", headers: { "Content-Type": "application/json" } });
    await f("https://other.example/x");
    const first = new Headers(calls[0].init?.headers);
    expect(first.get("Authorization")).toBe("Bearer tok");
    expect(first.get("Content-Type")).toBe("application/json");
    expect(calls[0].init?.method).toBe("POST");
    expect(calls[1].init).toBeUndefined();
  });

  it("keeps an explicit Authorization header and handles Request objects", async () => {
    const { calls, inner } = recorder();
    const f = authFetch(inner, "http://127.0.0.1:8765", "tok", "http://localhost:5173");
    await f("http://127.0.0.1:8765/health", { headers: { Authorization: "Bearer other" } });
    await f(new Request("http://127.0.0.1:8765/chats"));
    expect(new Headers(calls[0].init?.headers).get("Authorization")).toBe("Bearer other");
    expect((calls[1].input as Request).headers.get("Authorization")).toBe("Bearer tok");
  });
});
