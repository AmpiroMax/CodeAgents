import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ModelsApiError,
  deleteModel,
  fetchLocalModels,
  fitTooltip,
  formatBytes,
  initialPull,
  pullModel,
  reducePull,
  type LocalModel,
  type PullState,
} from "./localModels";

const GB = 1024 ** 3;

function ndjson(rows: unknown[]): Response {
  return new Response(rows.map((r) => JSON.stringify(r)).join("\n") + "\n", { status: 200 });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("formatting", () => {
  it("formats sizes in GB / MB", () => {
    expect(formatBytes(51 * GB)).toBe("51.0 GB");
    expect(formatBytes(134 * GB)).toBe("134 GB");
    expect(formatBytes(986 * 1024 ** 2)).toBe("986 MB");
    expect(formatBytes(null)).toBe("—");
  });

  it("explains the memory estimate", () => {
    const m = {
      num_ctx: 32768,
      memory: {
        weights_bytes: 5 * GB,
        kv_cache_bytes: 4 * GB,
        overhead_bytes: GB,
        total_bytes: 10 * GB,
        kv_source: "estimate",
      },
    } as LocalModel;
    const tip = fitTooltip(m, 27 * GB);
    expect(tip).toContain("KV cache at 32k ctx 4.0 GB (rough");
    expect(tip).toContain("≈ 10.0 GB of 27.0 GB");
  });
});

describe("reducePull", () => {
  it("tracks progress until done", () => {
    let s: PullState = initialPull("m:1b");
    s = reducePull(s, { type: "start", model: "m:1b", download_bytes: 100, free_bytes: 10 });
    expect(s.downloadBytes).toBe(100);
    s = reducePull(s, { type: "progress", status: "pulling abc", overall_total: 200, overall_completed: 50 });
    expect(s.percent).toBe(25);
    s = reducePull(s, { type: "progress", status: "verifying sha256 digest", overall_total: null, overall_completed: null });
    expect(s.status).toBe("verifying sha256 digest");
    expect(s.percent).toBe(25);
    s = reducePull(s, { type: "done", model: "m:1b" });
    expect(s).toMatchObject({ phase: "done", percent: 100 });
  });

  it("keeps the error message", () => {
    const s = reducePull(initialPull("m"), { type: "error", message: "Stopped: disk", code: "disk_space" });
    expect(s).toMatchObject({ phase: "error", error: "Stopped: disk" });
  });
});

describe("HTTP", () => {
  it("passes the context override", async () => {
    const fetchMock = vi.fn(async (_url: string) => new Response(JSON.stringify({ models: [] }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await fetchLocalModels("http://h", 8192);
    expect(fetchMock.mock.calls[0]![0]).toBe("http://h/models/local?ctx=8192");
    await fetchLocalModels("", 0);
    expect(fetchMock.mock.calls[1]![0]).toBe("/models/local");
  });

  it("streams a pull into states", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        ndjson([
          { type: "start", model: "m", download_bytes: 10, free_bytes: 100 },
          { type: "progress", status: "pulling", overall_total: 10, overall_completed: 10 },
          { type: "done", model: "m" },
        ]),
      ),
    );
    const seen: string[] = [];
    const final = await pullModel("", "m", (s) => seen.push(s.phase));
    expect(final.phase).toBe("done");
    expect(seen.at(-1)).toBe("done");
  });

  it("marks a stream that ends without done as failed", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(ndjson([{ type: "start", model: "m", download_bytes: null, free_bytes: 1 }])));
    const final = await pullModel("", "m", () => undefined);
    expect(final.phase).toBe("error");
  });

  it("surfaces a refused download as disk_space", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ error: "disk_space", message: "Not enough disk space" }), { status: 507 }),
      ),
    );
    const err = await pullModel("", "big", () => undefined).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ModelsApiError);
    expect((err as ModelsApiError).code).toBe("disk_space");
    expect((err as ModelsApiError).message).toBe("Not enough disk space");
  });

  it("deletes with the name repeated as confirmation", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(new Response(JSON.stringify({ deleted: "m", freed_bytes: 1 }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await deleteModel("", "m");
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/models/delete");
    expect(JSON.parse(String(init.body))).toEqual({ model: "m", confirm: "m" });
  });
});
