import { createJsonClient, jsonRequest } from "./jsonRequest";

export type RuntimeMetric = {
  value: number | null;
  kind: "exact" | "estimate" | "unknown";
  source: string | null;
};

export type ArchitectureDimension =
  | "block_count" | "nextn_predict_layers" | "expert_count" | "expert_used_count" | "embedding_length"
  | "feed_forward_length" | "expert_feed_forward_length" | "expert_shared_feed_forward_length"
  | "attention_head_count" | "attention_head_count_kv";

export type RuntimeArchitecture = Record<ArchitectureDimension, number | null> & {
  arch: string | null;
  source: "ollama_show" | "gguf_header" | "ollama_show+mlx_config" | null;
  decoder_block_count?: number | null;
  full_attention_interval?: number | null;
  loop?: { core_start: number; core_end: number; num_passes: number } | null;
  by_block: Partial<Record<ArchitectureDimension, number[]>>;
};

export type RuntimeModel = {
  architecture?: RuntimeArchitecture;
  weight_file?: RuntimeMetric;
  model: string;
  key: string | null;
  provider: string;
  backend: string;
  active_requests: number;
  loaded: boolean | null;
  can_unload: boolean;
  context: {
    requested_tokens: number | null;
    override_tokens: number | null;
    next_request_tokens: number | null;
    effective_tokens: number | null;
    default_tokens: number | null;
    nominal_tokens: number | null;
    engine_max_tokens: number | null;
    safe_max_tokens: number | null;
    absolute_max_tokens: number | null;
    absolute_max_source: "codeagents" | "provider" | "ollama_engine" | "model_metadata" | null;
    max_tokens: number | null;
    source: string | null;
    editable: boolean;
    busy: boolean;
  };
  memory: Record<"total" | "weights" | "kv_cache" | "input" | "output", RuntimeMetric>;
  parameters: Record<"total" | "active", RuntimeMetric>;
};

export type RuntimeModels = { models: RuntimeModel[]; selected: RuntimeModel | null };
export type RuntimeContextUpdate =
  | { context_window: number | null; safe_max_tokens?: number | null }
  | { context_window?: number | null; safe_max_tokens: number | null };

export const MIN_CONTEXT_TOKENS = 256;
export const MAX_CONTEXT_TOKENS = 4_194_304;

export function parseContextTokens(value: string, max: number): number | null {
  if (!/^\d+$/.test(value)) return null;
  const tokens = Number(value);
  return Number.isSafeInteger(tokens) && tokens >= MIN_CONTEXT_TOKENS && tokens <= max ? tokens : null;
}

export type MacTelemetry = {
  thermal_state: "nominal" | "fair" | "serious" | "critical" | null;
  cpu_frequency_mhz: number | null;
  gpu_frequency_mhz: number | null;
  source: string | null;
};

const request = createJsonClient(async (response) => {
  const body = (await response.json().catch(() => null)) as {
    message?: string;
    error?: string;
  } | null;
  return new Error(body?.message || body?.error || `Runtime API returned HTTP ${response.status}`);
});

export async function fetchRuntimeModels(
  base: string, model?: string | null, signal?: AbortSignal,
): Promise<RuntimeModels> {
  const query = model ? `?model=${encodeURIComponent(model)}` : "";
  return request(`${base}/runtime/models${query}`, { signal });
}

/** Poll serially and drop responses from a disposed or superseded request. */
export function pollRuntimeModels(base: string, model: string | null, {
  interval, onModels, onError, isCurrent,
}: {
  interval: number;
  onModels: (models: RuntimeModels) => void;
  onError?: (error: unknown) => void;
  isCurrent?: () => boolean;
}): () => void {
  const controller = new AbortController();
  const active = () => !controller.signal.aborted && (isCurrent?.() ?? true);
  let timer: ReturnType<typeof setTimeout> | undefined;
  async function poll() {
    try {
      const models = await fetchRuntimeModels(base, model, controller.signal);
      if (active()) onModels(models);
    } catch (error) {
      if (active()) onError?.(error);
    } finally {
      if (active()) timer = setTimeout(() => void poll(), interval);
    }
  }
  void poll();
  return () => { controller.abort(); clearTimeout(timer); };
}

export async function setRuntimeContext(
  base: string, model: string, update: RuntimeContextUpdate,
): Promise<RuntimeModel> {
  return request(`${base}/runtime/context`, jsonRequest("POST", { model, ...update }));
}

export async function unloadRuntimeModel(
  base: string, model: string, provider: string,
): Promise<{ unloaded: string }> {
  return request(`${base}/runtime/unload`, jsonRequest("POST", { model, provider }));
}
