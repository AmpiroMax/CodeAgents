/** Client for the news feed («Лента») and scheduler endpoints.
 *
 *  Backend: src/codeagents/surfaces/http/news_routes.py. Pure helpers
 *  (query strings, keyword parsing, relative times) are exported for tests. */

export type NewsArticle = {
  id: number;
  title: string;
  url: string;
  publisher: string;
  source: string;
  published: string | null;
  lang: string | null;
  snippet: string;
  wire_copy_of?: number;
  discussion?: string;
};

export type NewsCluster = {
  id: number;
  title: string;
  size: number;
  sources: number;
  publishers: string[];
  single_source: boolean;
  watch: string[];
  score: number;
  first_seen: string | null;
  last_seen: string | null;
  articles: NewsArticle[];
};

export type ClustersPayload = {
  since: string | null;
  until: string | null;
  articles: number;
  clusters: NewsCluster[];
};

export type DigestInfo = {
  key: string;
  markdown: string;
  period?: string;
  method?: string;
  model?: string;
  stories?: number;
  generated_iso?: string;
};

export type DigestListItem = { key: string; period: "day" | "week"; date: string; modified: string };

export type WatchTopic = {
  name: string;
  keywords: string[];
  threshold: number;
  notify: boolean;
};

export type BackgroundRun = {
  running: boolean;
  started?: string;
  finished?: string;
  ok?: boolean;
  error?: string;
  result?: Record<string, unknown>;
};

export type NewsStatus = {
  store: {
    articles: number;
    clusters: number;
    last_24h: { articles: number; clusters: number };
  };
  embedding_model: string | null;
  last_run: { started?: string; finished?: string; new?: number; fetched?: number } | null;
  sources: Array<{ name: string; kind: string; enabled: boolean; status: string | null; error: string | null }>;
  watchlist: string[];
  background: Record<string, BackgroundRun>;
};

export type JobRow = {
  name: string;
  description: string;
  schedule: string;
  command: string;
  enabled: boolean;
  running: boolean;
  last_status: string | null;
  last_started: string | null;
  last_finished: string | null;
  duration: number | null;
  next_run: string | null;
  runs: number;
  failures: number;
};

export type JobsPayload = {
  jobs: JobRow[];
  launchd: { installed: boolean; loaded: boolean; plist: string; interval: number | null };
};

export type FeedRange = "24h" | "3d" | "7d";

export const FEED_RANGES: Array<{ id: FeedRange; label: string }> = [
  { id: "24h", label: "24 ч" },
  { id: "3d", label: "3 дня" },
  { id: "7d", label: "неделя" },
];

export function clustersQuery(range: FeedRange, limit = 60, lang?: string): string {
  const params = new URLSearchParams({ since: range, limit: String(limit) });
  if (lang) params.set("lang", lang);
  return params.toString();
}

/** "Qwen, Ollama\nробот" → ["Qwen", "Ollama", "робот"] (deduped, case-insensitive). */
export function parseKeywords(text: string): string[] {
  const out: string[] = [];
  for (const part of text.split(/[,\n]/)) {
    const word = part.trim();
    if (word && !out.some((w) => w.toLowerCase() === word.toLowerCase())) out.push(word);
  }
  return out;
}

/** Short Russian relative time: "5 мин назад", "3 ч назад", "2 дн назад". */
export function relativeTime(iso: string | null | undefined, now: number = Date.now()): string {
  if (!iso) return "";
  const then = Date.parse(iso);
  if (Number.isNaN(then)) return "";
  const minutes = Math.round((now - then) / 60000);
  if (minutes < 1) return "только что";
  if (minutes < 60) return `${minutes} мин назад`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} ч назад`;
  return `${Math.round(hours / 24)} дн назад`;
}

/** "In 25 min" style label for the next job run. */
export function untilTime(iso: string | null | undefined, now: number = Date.now()): string {
  if (!iso) return "—";
  const then = Date.parse(iso);
  if (Number.isNaN(then)) return "—";
  const minutes = Math.round((then - now) / 60000);
  if (minutes <= 0) return "сейчас";
  if (minutes < 60) return `через ${minutes} мин`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `через ${hours} ч`;
  return `через ${Math.round(hours / 24)} дн`;
}

export function clusterMeta(cluster: NewsCluster): string {
  return `${cluster.size} ${plural(cluster.size, "статья", "статьи", "статей")} · ${cluster.sources} ${plural(cluster.sources, "источник", "источника", "источников")}`;
}

export function plural(n: number, one: string, few: string, many: string): string {
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few;
  return many;
}

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let message = `${r.status}`;
    try {
      const body = (await r.json()) as { error?: string };
      if (body.error) message = body.error;
    } catch {
      // keep the status code
    }
    throw new Error(message);
  }
  return (await r.json()) as T;
}

export async function fetchClusters(base: string, range: FeedRange): Promise<ClustersPayload> {
  return json(await fetch(`${base}/news/clusters?${clustersQuery(range)}`));
}

export async function fetchNewsStatus(base: string): Promise<NewsStatus> {
  return json(await fetch(`${base}/news/status`));
}

export async function fetchDigest(
  base: string,
  period: "day" | "week",
  date?: string,
): Promise<{ digest: DigestInfo | null; available: DigestListItem[] }> {
  const params = new URLSearchParams({ period });
  if (date) params.set("date", date);
  return json(await fetch(`${base}/news/digest?${params.toString()}`));
}

function post(base: string, path: string, body: unknown): Promise<Response> {
  return fetch(`${base}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function startFetch(base: string): Promise<{ started: boolean; running: boolean }> {
  return json(await post(base, "/news/fetch", {}));
}

export async function startDigest(
  base: string,
  period: "day" | "week",
): Promise<{ started: boolean; running: boolean }> {
  return json(await post(base, "/news/digest", { period }));
}

/** The user's watchlist and the file it lives in (``.codeagents/news/watchlists.toml``,
 * seeded from the shipped ``registry/news/watchlists.toml``). */
export async function fetchWatchlist(
  base: string,
): Promise<{ topics: WatchTopic[]; file: string | null }> {
  const body = await json<{ topics?: WatchTopic[]; file?: string }>(
    await fetch(`${base}/news/watchlists`),
  );
  return { topics: body.topics ?? [], file: body.file ?? null };
}

export async function saveWatch(
  base: string,
  topic: { name: string; keywords: string[]; threshold?: number; notify?: boolean },
): Promise<WatchTopic> {
  const body = await json<{ topic: WatchTopic }>(await post(base, "/news/watchlists", topic));
  return body.topic;
}

export async function deleteWatch(base: string, name: string): Promise<void> {
  await json(
    await fetch(`${base}/news/watchlists/${encodeURIComponent(name)}`, { method: "DELETE" }),
  );
}

export async function fetchJobs(base: string): Promise<JobsPayload> {
  return json(await fetch(`${base}/jobs`));
}
