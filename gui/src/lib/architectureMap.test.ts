import { describe, expect, it } from "vitest";
import { blockLabel, decoderBlocks, dimension, ffnBranch, indexPage, initialCamera, modelGroup, neuronValue, parentLocation,
  streamKey, visibleHistogram, zoomAt, type MapSample } from "./architectureMap";

const ffn: MapSample = { layer: 0, tensor: "ffn-0", sample_kind: "ffn",
  runId: "r", token_index: 0, neurons: [{ index: 0, value: 0 }] };

describe("FFN branch in the architecture map", () => {
  const meta = { model: "sage", arch: "qwen35moe", feed_forward_length: 2048,
    expert_feed_forward_length: 512, expert_shared_feed_forward_length: 768 };
  const swiglu = { ...ffn, sample_kind: "ffn" as const, tensor: "ffn_swiglu-0" };
  const shared = "FFN общего эксперта";

  it("uses the shared expert dimension before capture and the selected row width after capture", () => {
    expect(ffnBranch(meta, 0, [])).toEqual({ label: shared, width: 768 });
    expect(ffnBranch(meta, 0, [swiglu])).toEqual({ label: shared, width: 768 });
    expect(ffnBranch({ ...meta, by_block: { expert_shared_feed_forward_length: [320] } }, 0, []))
      .toEqual({ label: shared, width: 320 });
    const row_stats = { width: 384, rows: 1, strongest: [], weakest: [], frequent: [],
      rare: [], histogram: { edges: [0, 1], counts: [384] } };
    expect(ffnBranch(meta, 0, [{ ...swiglu, row_stats }])).toEqual({ label: shared, width: 384 });
    expect(ffnBranch(meta, 0, [{ ...swiglu, tensor: "custom-0", row_stats }]))
      .toEqual({ label: "FFN", width: 384 });
  });

  it("keeps missing dimensions, mismatched tensors and mixed streams distinct", () => {
    const unknown = { label: "FFN", width: null };
    for (const missing of [null, 0]) {
      const partial = { ...meta, expert_shared_feed_forward_length: missing };
      expect(ffnBranch(partial, 0, [])).toEqual(unknown);
      expect(ffnBranch(partial, 0, [swiglu])).toEqual({ label: shared, width: null });
    }
    for (const tensor of ["ffn_swiglu-1", "ffn_silu-0", "custom-0"]) {
      const other = { ...swiglu, tensor };
      expect(ffnBranch(meta, 0, [other])).toEqual(unknown);
      expect(ffnBranch(meta, 0, [swiglu, other])).toEqual(unknown);
    }
    expect(ffnBranch(undefined, 0, [swiglu])).toEqual(unknown);
    expect(ffnBranch({ ...meta, arch: "llama" }, 0, [swiglu])).toEqual({ label: "FFN", width: 2048 });
  });
});

describe("architecture and observation coordinates", () => {
  it("keeps request, tensor, anonymous runs and model boundaries", () => {
    expect(streamKey(ffn)).not.toBe(streamKey({ ...ffn, request_id: "a" }));
    expect(streamKey({ ...ffn, request_id: "a" })).not.toBe(streamKey({ ...ffn, request_id: "b" }));
    expect(streamKey(ffn)).not.toBe(streamKey({ ...ffn, tensor: "other" }));
    expect(modelGroup(ffn)).not.toBe(modelGroup({ ...ffn, runId: "s" }));
    expect(modelGroup(ffn)).not.toBe(modelGroup({ model: "r" }));
  });
  it("paginates known widths and sparse observations without filling unknown indices", () => {
    expect(indexPage(undefined, [19, 0, 19], 49).ids).toEqual([0,19]);
    expect(indexPage(10,[0,12],1).ids).toEqual([8,9,12]);
    expect(indexPage(131072,[],16383).ids.at(-1)).toBe(131071);
    expect(indexPage(undefined,[],3).ids).toEqual([]);
    expect(dimension({ model: "fixture", by_block: { attention_head_count: [5,2] } }, "attention_head_count",1)).toBe(2);
  });
  it("keeps physical indices across the Sage MTP boundary and Inkling loop", () => {
    const sage = { model: "sage", arch: "qwen35moe", block_count: 41, nextn_predict_layers: 1 };
    expect(decoderBlocks(sage)).toBe(40);
    expect(blockLabel(sage, 39)).toBe("Слой 39");
    expect(blockLabel(sage, 40)).toBe("MTP · блок 40");
    expect(decoderBlocks({ ...sage, arch: "unknown" })).toBeNull();
    expect(decoderBlocks({ ...sage, nextn_predict_layers: null })).toBeNull();
    const inkling = { model: "inkling", block_count: 24, decoder_block_count: 24,
      loop: { core_start: 6, core_end: 18, num_passes: 3 } };
    expect([5, 6, 17, 18].map(id => blockLabel(inkling, id)))
      .toEqual(["Слой 5", "Слой 6 ×3", "Слой 17 ×3", "Слой 18"]);
  });
  it("preserves the point below the cursor including at the zoom limit", () => {
    let c = { ...initialCamera, x: -14, y: 8 };
    const x = 72, y = 40;
    const localX = (x-c.x)/c.scale, localY = (y-c.y)/c.scale;
    for (const factor of [1.4, 8, 0.5]) {
      c = zoomAt(c,x,y,factor);
      expect(localX*c.scale+c.x).toBeCloseTo(x);
      expect(localY*c.scale+c.y).toBeCloseTo(y);
    }
    expect(parentLocation({layer: 0, branch: "ffn", index: 0})).toEqual({layer: 0, branch:"ffn"});
  });
  it("keeps signed ranked values, genuine zero and missing measurements distinct", () => {
    const stats = { width: 30, rows: 1, strongest: [], weakest: [], rare: [],
      frequent: [{index:18,value:-4.5,mean_abs:4.5,strong_fraction:1}], histogram: {edges: [0,5],counts:[30]} };
    expect(neuronValue({ ...ffn, row_stats: stats },18)).toBe(-4.5);
    expect(neuronValue(ffn,0)).toBe(0);
    expect(neuronValue(ffn,18)).toBeUndefined();
    expect(visibleHistogram([]).counts).toEqual([]);
    expect(visibleHistogram([0,0]).counts).toEqual([2]);
    expect(visibleHistogram([-2,1,0]).counts.reduce((a,b) => a+b)).toBe(3);
  });
});
