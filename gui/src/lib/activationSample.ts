type SamplePosition = {
  request_id?: string;
  layer: number;
  token_index: number;
  tensor: string;
  phase?: string;
  marker?: "</think>" | "<tool_call>";
  seq?: number;
};

export type RankedNeuron = { index: number; value?: number; mean_abs: number; strong_fraction: number };
export type ActivationRowStats = {
  width: number; rows: number; strongest: RankedNeuron[]; weakest: RankedNeuron[];
  frequent: RankedNeuron[]; rare: RankedNeuron[]; histogram: { edges: number[]; counts: number[] };
};

export type ActivationSample = SamplePosition & (
  | { sample_kind: "ffn"; neurons: { index: number; value: number }[]; row_stats?: ActivationRowStats }
  | { sample_kind: "moe_router"; expert_ids: number[] }
);

// Keep enough measurements to display a complete multi-layer snapshot.
export const SAMPLE_LIMIT = 256;
export const CAPTURE_SCOPE = "Карта обновляется в начале ответа и затем каждые 64 позиции. Выбранный слой измеряется подробнее.";

function index(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function validRowStats(value: unknown): value is ActivationRowStats {
  if (!value || typeof value !== "object") return false;
  const stats = value as Partial<ActivationRowStats>;
  const width = stats.width;
  if (!index(width) || width < 1 || width > 131072 || !index(stats.rows) || !stats.rows) return false;
  for (const list of [stats.strongest, stats.weakest, stats.frequent, stats.rare]) {
    if (!Array.isArray(list) || !list.length || list.length > 8 || !list.every(n => n &&
      index(n.index) && n.index < width && (n.value === undefined || Number.isFinite(n.value)) &&
      Number.isFinite(n.mean_abs) && n.mean_abs >= 0 &&
      Number.isFinite(n.strong_fraction) && n.strong_fraction >= 0 && n.strong_fraction <= 1)) return false;
    if (new Set(list.map(n => n.index)).size !== list.length) return false;
  }
  const h = stats.histogram;
  return !!h && Array.isArray(h.edges) && Array.isArray(h.counts) && h.counts.length > 0 &&
    h.counts.length <= 32 && h.edges.length === h.counts.length + 1 &&
    h.edges.every((edge, i) => Number.isFinite(edge) && edge >= 0 && (!i || edge > h.edges[i - 1])) &&
    h.counts.every(index) && h.counts.reduce((sum, count) => sum + count, 0) === width;
}

export function readActivationSample(row: Record<string, unknown>): ActivationSample | null {
  if (row.type !== "activation_sample" || !index(row.layer) || !index(row.token_index)
    || typeof row.tensor !== "string" || !row.tensor.trim() || !Array.isArray(row.neurons)
    || (row.phase != null && typeof row.phase !== "string")) return null;
  const position: SamplePosition = {
    layer: row.layer, token_index: row.token_index, tensor: row.tensor,
    ...(typeof row.request_id === "string" && row.request_id.length > 0 && row.request_id.length <= 64
      ? { request_id: row.request_id } : {}),
    ...(index(row.seq) ? { seq: row.seq } : {}),
    ...(typeof row.phase === "string" ? { phase: row.phase } : {}),
    ...(row.marker === "</think>" || row.marker === "<tool_call>" ? { marker: row.marker } : {}),
  };
  if (row.sample_kind === "moe_router") {
    if (row.neurons.length || !Array.isArray(row.expert_ids) || !row.expert_ids.every(index)) return null;
    return { ...position, sample_kind: "moe_router", expert_ids: [...row.expert_ids] };
  }
  // Original FFN events predate the sample_kind discriminator.
  if (row.sample_kind !== undefined && row.sample_kind !== "ffn") return null;
  const neurons: { index: number; value: number }[] = [];
  for (const neuron of row.neurons) {
    if (!neuron || !index(neuron.index) || typeof neuron.value !== "number"
      || !Number.isFinite(neuron.value)) return null;
    neurons.push({ index: neuron.index, value: neuron.value });
  }
  return { ...position, sample_kind: "ffn", neurons,
    ...(validRowStats(row.row_stats) ? { row_stats: row.row_stats } : {}) };
}
