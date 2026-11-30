import { optionalJson } from "./jsonRequest";
import { readNdjsonStream } from "./ndjson";
import { followStream } from "./streamRetry";
import type { MacTelemetry } from "./runtimeTelemetry";

export type MetricsSnapshot = {
  t: number;
  cpu_percent: number;
  rss_mb: number;
  ram_total_mb: number;
  ram_used_percent: number;
  mac?: MacTelemetry;
  gpu: {
    ok: boolean;
    gpus: Array<{
      name: string;
      memory_used_mb: number;
      memory_total_mb: number;
      utilization_percent: number;
    }>;
  };
  ollama_ps: {
    ok: boolean;
    models: Array<{ name?: string; model?: string; size?: number }>;
  };
};

export async function fetchMetricsHistory(
  base: string,
): Promise<MetricsSnapshot[]> {
  const j = await optionalJson<{ samples?: MetricsSnapshot[] }>(`${base}/metrics/history`);
  return j?.samples ?? [];
}

/** The history request can finish after the live stream has already replayed samples. */
export function mergeMetrics(older: MetricsSnapshot[], newer: MetricsSnapshot[], limit: number): MetricsSnapshot[] {
  if (newer.length === 1 && (!older.length || newer[0].t > older[older.length - 1].t)) {
    return [...older.slice(Math.max(0, older.length + 1 - limit)), newer[0]];
  }
  const byTime = new Map([...older, ...newer].map(point => [point.t, point]));
  return [...byTime.values()].sort((a, b) => a.t - b.t).slice(-limit);
}

async function* openFeed(base: string, signal: AbortSignal) {
  const response = await fetch(`${base}/metrics/stream`, { signal });
  if (!response.ok || !response.body) throw new Error(`HTTP ${response.status}`);
  yield* readNdjsonStream<MetricsSnapshot>(response.body, {
    completeLinesOnly: true,
    parse(line) {
      try {
        const row = JSON.parse(line);
        if (Number.isFinite(row?.t)) return row;
      } catch { /* ignore malformed samples */ }
    },
  });
}

type Listener = (snapshot: MetricsSnapshot) => void;
const feeds = new Map<string, { listeners: Set<Listener>; controller: AbortController; latest?: MetricsSnapshot }>();

export function subscribeMetrics(base: string, onSnapshot: Listener): () => void {
  let feed = feeds.get(base);
  if (!feed) {
    feed = { listeners: new Set(), controller: new AbortController() };
    feeds.set(base, feed);
    const current = feed;
    void followStream(signal => openFeed(base, signal), current.controller.signal, snapshot => {
      current.latest = snapshot;
      for (const deliver of [...current.listeners]) {
        if (current.listeners.has(deliver)) deliver(snapshot);
      }
    });
  }
  // Independent leases, even when the same callback subscribes twice.
  const deliver: Listener = snapshot => {
    try { onSnapshot(snapshot); } catch { /* one panel cannot break the feed */ }
  };
  feed.listeners.add(deliver);
  if (feed.latest) deliver(feed.latest);
  return () => {
    if (feed.listeners.delete(deliver) && !feed.listeners.size) {
      feed.controller.abort();
      feeds.delete(base);
    }
  };
}
