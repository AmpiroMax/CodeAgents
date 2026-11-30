import type { ActivationSample } from "./activationSample";

import type { ArchitectureDimension, RuntimeArchitecture } from "./runtimeTelemetry";

export type Architecture = { model: string } & Partial<RuntimeArchitecture>;
export function dimension(meta: Architecture | undefined, field: ArchitectureDimension, layer?: number) {
  if (layer !== undefined && meta?.by_block?.[field]) return meta.by_block[field]?.[layer] ?? null;
  return meta?.[field] ?? null;
}

export function decoderBlocks(meta?: Architecture) {
  if (meta?.decoder_block_count != null) return meta.decoder_block_count;
  const blocks = meta?.block_count, mtp = meta?.nextn_predict_layers;
  // Older telemetry only supplies the raw Qwen GGUF counts.
  return meta?.arch === "qwen35moe" && blocks != null && mtp != null && mtp >= 0 && mtp < blocks
    ? blocks - mtp : null;
}

export function blockLabel(meta: Architecture | undefined, id: number) {
  const decoder = decoderBlocks(meta);
  if (decoder != null && meta?.nextn_predict_layers && id >= decoder && id < (meta.block_count ?? 0))
    return `MTP · блок ${id}`;
  const loop = meta?.loop;
  if (loop && id >= loop.core_start && id < loop.core_end) return `Слой ${id} ×${loop.num_passes}`;
  return `Слой ${id}`;
}

export type MapSample = ActivationSample & { model?: string | null; runId?: string };
export type Branch = ActivationSample["sample_kind"];
export type Location = { layer?: number; branch?: Branch; index?: number };
/** A layer node can contain several captured tensors; a selected stream contains only one. */
export function ffnBranch(meta: Architecture | undefined, layer: number | undefined,
  samples: readonly Extract<MapSample, { sample_kind: "ffn" }>[]) {
  const last = samples.at(-1);
  if (layer === undefined || samples.some(s => s.layer !== layer || s.tensor !== last?.tensor)) {
    return { label: "FFN", width: null };
  }
  const measured = last?.row_stats?.width;
  if (meta?.arch === "qwen35moe") {
    const sharedWidth = dimension(meta, "expert_shared_feed_forward_length", layer);
    // build_layer_ffn uses build_ffn for the shared expert and build_moe_ffn for routed experts.
    const shared = last ? last.tensor === `ffn_swiglu-${layer}` : (sharedWidth ?? 0) > 0;
    return {
      label: shared ? "FFN общего эксперта" : "FFN",
      width: measured ?? (shared && sharedWidth != null && sharedWidth > 0 ? sharedWidth : null),
    };
  }
  return { label: "FFN", width: measured ?? dimension(meta, "feed_forward_length", layer) };
}
export const indexName = (branch: Branch, id: number) => (branch === "ffn" ? "Нейрон " : "Эксперт ") + id;

export function modelGroup(sample: { model?: string | null; runId?: string }) {
  return sample.model ? JSON.stringify(["model", sample.model]) : JSON.stringify(["run", sample.runId ?? null]);
}

export function streamKey(sample: MapSample) {
  return JSON.stringify([sample.runId ?? null, sample.request_id ?? null, sample.tensor]);
}

export function parentLocation({ layer, branch, index }: Location): Location {
  if (index !== undefined) return { layer, branch };
  return branch ? { layer } : {};
}

// Generate a single page even for a large FFN. Preserve sparse observed IDs outside metadata.
export function indexPage(width: number | null | undefined, observed: Iterable<number>, page: number, size = 8) {
  const count = width && Number.isSafeInteger(width) && width > 0 ? width : 0;
  const extra = [...new Set(observed)].filter(id => id >= count).sort((a, b) => a - b);
  const total = count + extra.length;
  const start = Math.max(0, Math.min(page, Math.ceil(total / size) - 1)) * size;
  const ids = Array.from({ length: Math.min(size, total - start) }, (_, i) =>
    start + i < count ? start + i : extra[start + i - count]);
  return { ids, total, start };
}

export type Camera = { x: number; y: number; scale: number };
export const initialCamera: Camera = { x: 0, y: 0, scale: 1 };
export function zoomAt(camera: Camera, x: number, y: number, factor: number): Camera {
  const scale = Math.max(0.6, Math.min(5, camera.scale * factor));
  const ratio = scale / camera.scale;
  return { x: x - (x - camera.x) * ratio, y: y - (y - camera.y) * ratio, scale };
}

export function visibleHistogram(values: number[]) {
  if (!values.length) return { edges: [], counts: [] };
  const max = values.reduce((v, n) => Math.max(v, Math.abs(n)), 0);
  if (max === 0) return { edges: [0, 0], counts: [values.length] };
  const counts = Array<number>(8).fill(0);
  for (const v of values) counts[Math.min(7, Math.floor(Math.abs(v) / max * 8))]++;
  return { edges: Array.from({ length: 9 }, (_, i) => max * (i / 8)), counts };
}


export function neuronValue(sample: MapSample, index: number): number | undefined {
  if (sample.sample_kind !== "ffn") return undefined;
  const direct = sample.neurons.find(n => n.index === index);
  if (direct) return direct.value;
  const stats = sample.row_stats;
  if (stats) for (const list of [stats.strongest, stats.weakest, stats.frequent, stats.rare]) {
    const value = list.find(n => n.index === index)?.value;
    if (value !== undefined) return value;
  }
}
