import { afterEach, describe, expect, it, vi } from "vitest";
import { confirmTool, nextMessageIndex, streamRequestBody, type WireMessage } from "./api";

describe("nextMessageIndex", () => {
  it("returns 0 for empty", () => {
    expect(nextMessageIndex([])).toBe(0);
  });

  it("returns max+1", () => {
    const m: WireMessage[] = [
      { role: "user", index: 0, content: [] },
      { role: "assistant", index: 2, content: [] },
    ];
    expect(nextMessageIndex(m)).toBe(3);
  });
});

describe("streamRequestBody", () => {
  it("includes mode when set", () => {
    const chat = {
      id: "abc",
      messages: [] as WireMessage[],
      meta: { title: "t" },
    };
    const body = streamRequestBody(chat, "code", "/ws", "plan");
    expect(body.mode).toBe("plan");
    expect(body.task).toBe("code");
    expect((body.chat as { id: string }).id).toBe("abc");
  });
});

describe("confirmTool", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("sends remember and the pattern only when remembering", async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ delivered: true })));
    vi.stubGlobal("fetch", fetchMock);
    await confirmTool("", "d1", true, false);
    await confirmTool("", "d2", true, true);
    await confirmTool("", "d3", true, true, "python3 -m pytest *");
    await confirmTool("", "d4", false, false, "ignored *");
    const bodies = fetchMock.mock.calls.map((call) => JSON.parse((call as unknown as [string, RequestInit])[1].body as string));
    expect(bodies).toEqual([
      { decision_id: "d1", approved: true, remember: false },
      { decision_id: "d2", approved: true, remember: true },
      { decision_id: "d3", approved: true, remember: true, remember_pattern: "python3 -m pytest *" },
      { decision_id: "d4", approved: false, remember: false },
    ]);
    expect((fetchMock.mock.calls[0] as unknown as [string])[0]).toBe("/chat/confirm");
  });
});
