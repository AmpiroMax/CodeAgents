import { describe, expect, it } from "vitest";
import type { InferenceModel } from "./api";
import type { AudioModelRow } from "./audio";
import {
  AUTO_MODEL,
  buildModelGroups,
  cloudTooltip,
  findPickerModel,
  flattenGroups,
  isAutoModel,
  normalizeAudioModels,
  normalizeModelInfo,
  normalizeProviderInfo,
  providerHost,
  type ModelInfo,
  type ProviderInfo,
} from "./models";

const provider = (id: string, extra: Partial<ProviderInfo> = {}): ProviderInfo => ({
  id,
  kind: "openai_compat",
  base_url: "http://localhost:11434/v1",
  locality: "local",
  auth_scheme: "bearer",
  key_source: null,
  has_key: false,
  default: false,
  embeddings: false,
  models: [],
  ...extra,
});

const model = (key: string, name: string, providerId: string | null, locality: "local" | "cloud" = "local"): ModelInfo => ({
  key,
  name,
  role: key,
  context_tokens: 32768,
  provider: providerId,
  locality,
});

const installed = (name: string, display = name): InferenceModel => ({
  key: name,
  display_name: display,
  backend: "ollama",
  runtime_model: name,
});

const listens = (key: string, name: string, can: boolean, prov = "default"): AudioModelRow => ({
  key,
  name,
  provider: prov,
  can_listen: can,
  max_clip_s: can ? 30 : null,
  source: "test",
});

const providers = [
  provider("default", { default: true }),
  provider("openrouter", { base_url: "https://openrouter.ai/api/v1", locality: "cloud", has_key: true }),
  provider("llamacpp", { base_url: "http://127.0.0.1:8080/v1" }),
];

describe("buildModelGroups", () => {
  const groups = buildModelGroups({
    providers,
    models: [
      model("general", "gemma4:31b", "default"),
      model("muse", "meta/muse-spark-1.3", "openrouter", "cloud"),
      model("omni", "qwen3-omni", "llamacpp"),
      model("listen", "gemma4:e4b", "default"),
    ],
    inference: [
      { key: "gemma4_general", display_name: "Gemma 4", backend: "ollama", runtime_model: "gemma4:31b", profile: "general" },
      installed("qwen2.5-coder:7b"),
      installed("gemma4:e4b"),
    ],
    audio: [
      listens("general", "gemma4:31b", false),
      listens("listen", "gemma4:e4b", true),
      listens("omni", "qwen3-omni", true, "llamacpp"),
    ],
  });

  it("groups by provider: default first, then local, then cloud", () => {
    expect(groups.map((g) => [g.provider, g.locality, g.isDefault])).toEqual([
      ["default", "local", true],
      ["llamacpp", "local", false],
      ["openrouter", "cloud", false],
    ]);
    expect(groups[2]!.host).toBe("openrouter.ai");
  });

  it("keeps runtime names for the default provider and keys elsewhere", () => {
    const ids = groups.map((g) => g.models.map((m) => m.id));
    expect(ids).toEqual([["gemma4:31b", "gemma4:e4b", "qwen2.5-coder:7b"], ["omni"], ["muse"]]);
  });

  it("uses registry display names and drops duplicates of profiles", () => {
    const general = groups[0]!.models[0]!;
    expect(general).toMatchObject({ label: "Gemma 4", runtimeName: "gemma4:31b", aliases: ["general"] });
    expect(general.detail).toContain("gemma4:31b");
    // gemma4:e4b is both a profile and installed — listed once.
    expect(flattenGroups(groups).filter((m) => m.runtimeName === "gemma4:e4b")).toHaveLength(1);
  });

  it("marks cloud models and models that can listen", () => {
    const all = flattenGroups(groups);
    const byId = (id: string) => all.find((m) => m.id === id)!;
    expect(byId("muse").locality).toBe("cloud");
    expect(byId("gemma4:31b").locality).toBe("local");
    expect(byId("gemma4:e4b").canListen).toBe(true);
    expect(byId("omni").canListen).toBe(true);
    expect(byId("gemma4:31b").canListen).toBe(false);
    expect(byId("qwen2.5-coder:7b").canListen).toBeNull();
  });

  it("finds the selection by id or alias", () => {
    expect(findPickerModel(groups, "general")?.id).toBe("gemma4:31b");
    expect(findPickerModel(groups, "meta/muse-spark-1.3")?.id).toBe("muse");
    expect(findPickerModel(groups, "muse")?.provider).toBe("openrouter");
    expect(findPickerModel(groups, "")).toBeNull();
    expect(findPickerModel(groups, "unknown:1b")).toBeNull();
  });

  it("selects by key when a bare name would be routed to another provider", () => {
    const g = buildModelGroups({
      providers: [provider("default", { default: true }), provider("ollama", { kind: "ollama" })],
      models: [model("general", "gemma4:31b", "default"), model("native", "gemma4:31b", "ollama")],
      inference: [installed("gemma4:31b")],
      audio: [],
    });
    expect(g.map((x) => x.models.map((m) => m.id))).toEqual([["general"], ["native"]]);
  });

  it("works with an old backend (no provider fields, no /providers)", () => {
    const g = buildModelGroups({
      providers: [],
      models: [model("general", "gemma4:31b", null)],
      inference: [installed("llama3:8b")],
      audio: [],
    });
    expect(g).toHaveLength(1);
    expect(g[0]).toMatchObject({ provider: "default", locality: "local", isDefault: true });
    expect(g[0]!.models.map((m) => m.id)).toEqual(["gemma4:31b", "llama3:8b"]);
  });

  it("puts installed models under the provider bare names are routed to", () => {
    const g = buildModelGroups({
      providers: [provider("default"), provider("ollama", { default: true, kind: "ollama" })],
      models: [],
      inference: [installed("llama3:8b")],
      audio: [],
    });
    expect(g.map((x) => x.provider)).toEqual(["ollama"]);
  });
});

describe("model lineup (Auto, shared models, utility profiles)", () => {
  const lineup = [
    model("general", "gemma4:31b", "default"),
    model("code", "qwen3.8:27b-mlx", "default"),
    model("reasoning", "qwen3.8:27b-mlx", "default"),
    model("fast", "qwen3.5:2b-q4_K_M", "default"),
    { ...model("titles", "qwen3.5:2b-q4_K_M", "default"), role: "titles" },
    { ...model("fim", "qwen2.5-coder:1.5b-base", "default"), role: "fim" },
  ];
  const groups = buildModelGroups({
    providers,
    models: lineup,
    inference: [installed("qwen2.5-coder:1.5b-base"), installed("llama3:8b")],
    audio: [],
  });
  const ids = flattenGroups(groups).map((m) => m.id);

  it("lists profiles sharing a model by key after the first", () => {
    expect(ids).toContain("qwen3.8:27b-mlx");
    expect(ids).toContain("reasoning");
    expect(findPickerModel(groups, "code")?.id).toBe("qwen3.8:27b-mlx");
    expect(findPickerModel(groups, "reasoning")?.runtimeName).toBe("qwen3.8:27b-mlx");
  });

  it("hides autocomplete and title models from the chat picker", () => {
    expect(ids).not.toContain("qwen2.5-coder:1.5b-base");
    expect(ids).not.toContain("titles");
    expect(ids).toContain("llama3:8b");
  });

  it("treats '' and 'auto' as Auto", () => {
    expect(AUTO_MODEL).toBe("auto");
    expect(isAutoModel("")).toBe(true);
    expect(isAutoModel("auto")).toBe(true);
    expect(isAutoModel("gemma4:31b")).toBe(false);
  });
});

describe("normalisation", () => {
  it("parses /models rows", () => {
    expect(normalizeModelInfo({ key: "general", name: "gemma4:31b", provider: "default", locality: "local" })).toMatchObject({
      key: "general",
      provider: "default",
      locality: "local",
    });
    expect(normalizeModelInfo({ key: "x", name: "y", locality: "mars" })).toMatchObject({ provider: null, locality: null });
    expect(normalizeModelInfo({})).toBeNull();
  });

  it("parses /providers rows (never a key, only has_key)", () => {
    const p = normalizeProviderInfo({
      id: "openrouter",
      kind: "openai_compat",
      base_url: "https://openrouter.ai/api/v1",
      locality: "cloud",
      has_key: true,
      default: false,
      models: ["muse", 3],
      healthy: false,
      error: "401",
    });
    expect(p).toMatchObject({ id: "openrouter", locality: "cloud", has_key: true, healthy: false, error: "401" });
    expect(p?.models).toEqual(["muse"]);
    expect(normalizeProviderInfo({ kind: "x" })).toBeNull();
    expect(normalizeProviderInfo({ id: "d" })).not.toHaveProperty("healthy");
  });

  it("parses /audio/models", () => {
    expect(
      normalizeAudioModels({
        models: [
          { key: "listen", name: "gemma4:e4b", provider: "default", can_listen: true, max_clip_s: 30, source: "ollama" },
          { name: "" },
          { key: "g", name: "gemma4:31b", can_listen: "yes", max_clip_s: null },
        ],
        transcribe_model: "gemma4:e4b",
      }),
    ).toEqual({
      models: [
        { key: "listen", name: "gemma4:e4b", provider: "default", can_listen: true, max_clip_s: 30, source: "ollama" },
        { key: "g", name: "gemma4:31b", provider: "", can_listen: false, max_clip_s: null, source: "" },
      ],
      transcribe_model: "gemma4:e4b",
    });
    expect(normalizeAudioModels(null)).toEqual({ models: [], transcribe_model: null });
    expect(
      normalizeAudioModels({ models: [], transcribe_model: "x", stt: { engine: "qwen3-asr", model: "m" } }).stt,
    ).toEqual({ engine: "qwen3-asr", model: "m" });
  });

  it("describes hosts and the cloud badge", () => {
    expect(providerHost("http://127.0.0.1:11434/v1")).toBe("127.0.0.1:11434");
    expect(providerHost("not a url")).toBe("not a url");
    expect(cloudTooltip("openrouter.ai")).toContain("leave this machine");
  });
});
