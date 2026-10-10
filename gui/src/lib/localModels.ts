/**
 * Model manager client: installed Ollama models with a memory-fit estimate,
 * free disk, guarded downloads and deletes (``/models/*`` on the backend).
 */
import { readNdjsonStream } from "./ndjson";

export type FitLabel = "fits" | "tight" | "wont_fit" | "unknown";

export type LocalModel = {
  name: string;
  size_bytes: number;
  family: string;
  parameter_size: string;
  quantization: string;
  num_ctx: number;
  ctx_source: string;
  max_context: number | null;
  memory: {
    weights_bytes: number;
    kv_cache_bytes: number;
    overhead_bytes: number;
    total_bytes: number;
    kv_source: string;
  };
  fit: FitLabel;
  loaded: { name: string; size_bytes: number; vram_bytes: number } | null;
};

export type DiskStatus = {
  path: string;
  total_bytes: number;
  free_bytes: number;
  low: boolean;
  warn_below_bytes: number;
  min_free_after_pull_bytes: number;
};

export type ModelsInventory = {
  ollama: { url: string; ok: boolean; error?: string };
  memory_limit: { bytes: number; source: string; ram_bytes: number };
  disk: DiskStatus;
  models: LocalModel[];
  loaded: { name: string; size_bytes: number; vram_bytes: number }[];
};

export class ModelsApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code: string,
  ) {
    super(message);
  }
}

async function failure(r: Response): Promise<ModelsApiError> {
  let code = "";
  let message = `HTTP ${r.status}`;
  try {
    const j = (await r.json()) as { error?: string; message?: string };
    code = j.error ?? "";
    message = j.message || j.error || message;
  } catch {
    // not JSON
  }
  return new ModelsApiError(message, r.status, code);
}

export async function fetchLocalModels(base: string, ctx?: number | null): Promise<ModelsInventory> {
  const q = ctx ? `?ctx=${ctx}` : "";
  const r = await fetch(`${base}/models/local${q}`);
  if (!r.ok) throw await failure(r);
  return (await r.json()) as ModelsInventory;
}

async function postJson<T>(base: string, path: string, body: unknown): Promise<T> {
  const r = await fetch(`${base}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw await failure(r);
  return (await r.json()) as T;
}

export function deleteModel(base: string, name: string): Promise<{ deleted: string; freed_bytes: number }> {
  return postJson(base, "/models/delete", { model: name, confirm: name });
}

export function unloadModel(base: string, name: string): Promise<{ unloaded: string }> {
  return postJson(base, "/models/unload", { model: name });
}

export type PullRow =
  | { type: "start"; model: string; download_bytes: number | null; free_bytes: number }
  | {
      type: "progress";
      status: string;
      overall_total: number | null;
      overall_completed: number | null;
    }
  | { type: "done"; model: string }
  | { type: "error"; message: string; code?: string };

export type PullState = {
  model: string;
  phase: "running" | "done" | "error";
  status: string;
  completed: number;
  total: number;
  /** 0..100 once sizes are known, else null. */
  percent: number | null;
  downloadBytes: number | null;
  error: string | null;
};

export function initialPull(model: string): PullState {
  return {
    model,
    phase: "running",
    status: "starting…",
    completed: 0,
    total: 0,
    percent: null,
    downloadBytes: null,
    error: null,
  };
}

/** Fold one NDJSON row of ``POST /models/pull`` into the progress state. */
export function reducePull(state: PullState, row: PullRow): PullState {
  switch (row.type) {
    case "start":
      return { ...state, downloadBytes: row.download_bytes, status: "pulling manifest" };
    case "progress": {
      const total = row.overall_total ?? state.total;
      const completed = row.overall_completed ?? state.completed;
      return {
        ...state,
        status: row.status || state.status,
        total,
        completed,
        percent: total > 0 ? Math.min(100, Math.floor((completed / total) * 100)) : state.percent,
      };
    }
    case "done":
      return { ...state, phase: "done", status: "installed", percent: 100 };
    case "error":
      return { ...state, phase: "error", error: row.message || "download failed" };
  }
  return state;
}

/**
 * Stream a download; ``onRow`` sees every row. Resolves with the final
 * state. A refused download (not enough disk) throws ``ModelsApiError``
 * with code ``disk_space``; aborting the signal cancels it server-side.
 */
export async function pullModel(
  base: string,
  name: string,
  onState: (state: PullState) => void,
  signal?: AbortSignal,
): Promise<PullState> {
  const r = await fetch(`${base}/models/pull`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: name }),
    signal,
  });
  if (!r.ok) throw await failure(r);
  let state = initialPull(name);
  onState(state);
  for await (const row of readNdjsonStream(r.body)) {
    state = reducePull(state, row as unknown as PullRow);
    onState(state);
  }
  if (state.phase === "running") {
    state = { ...state, phase: "error", error: "the download stream ended early" };
    onState(state);
  }
  return state;
}

const GB = 1024 ** 3;

export function formatBytes(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "—";
  if (n >= GB) return `${(n / GB).toFixed(n >= 100 * GB ? 0 : 1)} GB`;
  if (n >= 1024 ** 2) return `${Math.round(n / 1024 ** 2)} MB`;
  return `${Math.round(n / 1024)} KB`;
}

export function formatContext(tokens: number): string {
  return tokens >= 1024 ? `${Math.round(tokens / 1024)}k` : String(tokens);
}

export const FIT_TEXT: Record<FitLabel, string> = {
  fits: "fits",
  tight: "tight",
  wont_fit: "won't fit",
  unknown: "unknown",
};

export function fitTooltip(m: LocalModel, limitBytes: number): string {
  const mem = m.memory;
  const kvNote = mem.kv_source === "estimate" ? " (rough: architecture unknown)" : "";
  return [
    `weights ${formatBytes(mem.weights_bytes)}`,
    `KV cache at ${formatContext(m.num_ctx)} ctx ${formatBytes(mem.kv_cache_bytes)}${kvNote}`,
    `overhead ${formatBytes(mem.overhead_bytes)}`,
    `≈ ${formatBytes(mem.total_bytes)} of ${formatBytes(limitBytes)} GPU memory`,
  ].join("\n");
}

/** Context sizes offered by the dialog's selector (0 = as configured). */
export const CONTEXT_CHOICES = [0, 8192, 16384, 32768, 65536, 131072] as const;
