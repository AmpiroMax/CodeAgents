import { afterEach, describe, expect, it, vi } from "vitest";
import { fetchRuntimeModels, parseContextTokens, pollRuntimeModels, setRuntimeContext, type RuntimeContextUpdate } from "./runtimeTelemetry";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("parseContextTokens", () => {
  it("accepts whole tokens within the active ceiling", () => {
    expect(parseContextTokens("256", 2048)).toBe(256);
    expect(parseContextTokens("2048", 2048)).toBe(2048);
    for (const value of ["", "255", "2049", "300.0", "3e2", "-300", "9007199254740993"]) {
      expect(parseContextTokens(value, 2048)).toBeNull();
    }
  });
});

describe("setRuntimeContext", () => {
  it.each<RuntimeContextUpdate>([
    { safe_max_tokens: 2048 },
    { safe_max_tokens: null },
    { context_window: null },
    { context_window: 1024, safe_max_tokens: 2048 },
  ])("sends only the supplied settings %o", async (update) => {
    const row = { context: { safe_max_tokens: 2048 } };
    const fetch = vi.fn().mockResolvedValue(Response.json(row));
    vi.stubGlobal("fetch", fetch);
    expect(await setRuntimeContext("http://api", "code", update)).toEqual(row);
    expect(fetch).toHaveBeenCalledWith("http://api/runtime/context", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "code", ...update }),
    });
  });

  it("surfaces a busy response", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      Response.json({ error: "model_busy", message: "Model is processing a request." }, { status: 409 }),
    ));
    await expect(setRuntimeContext("http://api", "code", { safe_max_tokens: null }))
      .rejects.toThrow("Model is processing a request.");
  });
});

it("reads both legacy inventory and rows with architecture metadata", async () => {
  for (const row of [
    { model: "demo" },
    { model: "demo", architecture: { arch: "demo", expert_count: null, by_block: {} } },
  ]) {
    const body = { models: [row], selected: row };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json(body)));
    expect(await fetchRuntimeModels("http://api", "demo")).toEqual(body);
  }
});


it("discards a runtime poll superseded by a mutation and stops on disposal", async () => {
  vi.useFakeTimers();
  let respond!: (response: Response) => void;
  const fetch = vi.fn((_url: string, _init: RequestInit) => new Promise<Response>((resolve) => { respond = resolve; }));
  vi.stubGlobal("fetch", fetch);
  const onModels = vi.fn();
  let current = true;
  const stop = pollRuntimeModels("http://api", "m /", {
    interval: 1600, onModels, isCurrent: () => current,
  });
  const [, init] = fetch.mock.calls[0];
  current = false;
  respond(Response.json({ models: [], selected: null }));
  await vi.advanceTimersByTimeAsync(3200);
  expect(onModels).not.toHaveBeenCalled();
  expect(fetch).toHaveBeenCalledTimes(1);
  stop();
  expect(init.signal?.aborted).toBe(true);
});
