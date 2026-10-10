import { afterEach, describe, expect, it, vi } from "vitest";
import {
  clusterMeta,
  clustersQuery,
  deleteWatch,
  fetchClusters,
  fetchWatchlist,
  parseKeywords,
  plural,
  relativeTime,
  saveWatch,
  untilTime,
  type NewsCluster,
} from "./newsApi";

const NOW = Date.parse("2026-10-10T12:00:00+03:00");

describe("news helpers", () => {
  it("builds the clusters query", () => {
    expect(clustersQuery("24h")).toBe("since=24h&limit=60");
    expect(clustersQuery("7d", 10, "ru")).toBe("since=7d&limit=10&lang=ru");
  });

  it("parses keywords from commas and new lines, deduping case-insensitively", () => {
    expect(parseKeywords("Qwen, Ollama\nробот, qwen, ")).toEqual(["Qwen", "Ollama", "робот"]);
    expect(parseKeywords("   ")).toEqual([]);
  });

  it("formats relative and future times", () => {
    expect(relativeTime("2026-10-10T11:55:00+03:00", NOW)).toBe("5 мин назад");
    expect(relativeTime("2026-10-10T09:00:00+03:00", NOW)).toBe("3 ч назад");
    expect(relativeTime("2026-10-08T12:00:00+03:00", NOW)).toBe("2 дн назад");
    expect(relativeTime(null, NOW)).toBe("");
    expect(untilTime("2026-10-10T12:25:00+03:00", NOW)).toBe("через 25 мин");
    expect(untilTime("2026-10-10T11:00:00+03:00", NOW)).toBe("сейчас");
    expect(untilTime(null, NOW)).toBe("—");
  });

  it("declines Russian nouns", () => {
    expect(plural(1, "статья", "статьи", "статей")).toBe("статья");
    expect(plural(3, "статья", "статьи", "статей")).toBe("статьи");
    expect(plural(11, "статья", "статьи", "статей")).toBe("статей");
    expect(plural(22, "статья", "статьи", "статей")).toBe("статьи");
    const cluster = { size: 5, sources: 1 } as NewsCluster;
    expect(clusterMeta(cluster)).toBe("5 статей · 1 источник");
  });
});

describe("news requests", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("fetches clusters and surfaces API errors", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ clusters: [], articles: 0 }), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ error: "limit must be an integer" }), { status: 400 }));
    vi.stubGlobal("fetch", fetchMock);
    await expect(fetchClusters("http://x", "3d")).resolves.toMatchObject({ articles: 0 });
    expect(fetchMock.mock.calls[0][0]).toBe("http://x/news/clusters?since=3d&limit=60");
    await expect(fetchClusters("http://x", "3d")).rejects.toThrow("limit must be an integer");
  });

  it("posts and deletes watch topics", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ topic: { name: "Космос", keywords: ["ракета"], threshold: 0.6, notify: true } })),
      )
      .mockResolvedValueOnce(new Response(JSON.stringify({ removed: "Космос" })));
    vi.stubGlobal("fetch", fetchMock);
    const topic = await saveWatch("", { name: "Космос", keywords: ["ракета"] });
    expect(topic.name).toBe("Космос");
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/news/watchlists");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toEqual({ name: "Космос", keywords: ["ракета"] });
    await deleteWatch("", "Космос");
    expect(fetchMock.mock.calls[1][0]).toBe("/news/watchlists/%D0%9A%D0%BE%D1%81%D0%BC%D0%BE%D1%81");
  });

  it("lists the user's watchlist and where it is stored", async () => {
    const file = "/repo/.codeagents/news/watchlists.toml";
    const topic = { name: "Космос", keywords: ["ракета"], threshold: 0.6, notify: true };
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ topics: [topic], file })))
      .mockResolvedValueOnce(new Response(JSON.stringify({ topics: [] })));
    vi.stubGlobal("fetch", fetchMock);
    expect(await fetchWatchlist("")).toEqual({ topics: [topic], file });
    expect(fetchMock.mock.calls[0][0]).toBe("/news/watchlists");
    expect(await fetchWatchlist("")).toEqual({ topics: [], file: null });
  });
});
