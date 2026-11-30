/**
 * Model catalog for the picker: configured profiles (``GET /models``,
 * each with its ``provider`` and ``locality``), the providers themselves
 * (``GET /providers``), models installed in the default runtime
 * (``GET /inference/models``) and who can listen (``GET /audio/models``).
 *
 * Pure — the hooks fetch, this module normalises and groups.
 */
import type { InferenceModel } from "./api";
import type { AudioModelRow, AudioModelsResult } from "./audio";

export type Locality = "local" | "cloud";

/** One row of ``GET /models``. */
export type ModelInfo = {
  key: string;
  name: string;
  role: string;
  context_tokens: number;
  /** ``null`` on old backends (before the Inference Gateway). */
  provider: string | null;
  locality: Locality | null;
};

/** One row of ``GET /providers`` (``?health=1`` adds ``healthy``/``error``). */
export type ProviderInfo = {
  id: string;
  kind: string;
  base_url: string;
  locality: Locality;
  auth_scheme: string;
  key_source: string | null;
  has_key: boolean;
  default: boolean;
  embeddings: boolean;
  models: string[];
  canStartLocal?: boolean;
  activeModel?: string | null;
  healthy?: boolean;
  error?: string;
};

/** One choice in the picker. */
export type PickerModel = {
  /** Sent as ``model`` in ``POST /chats/{id}/messages``. */
  id: string;
  label: string;
  /** Secondary text (runtime name, profile key, role). */
  detail: string;
  /** Name the runtime knows the model by (e.g. ``gemma4:31b``). */
  runtimeName: string;
  /** Other values that select this row (a chat's ``last_model`` may hold
   *  the runtime name or the profile key). */
  aliases: string[];
  provider: string;
  locality: Locality;
  /** From ``/audio/models``; ``null`` when unknown. */
  canListen: boolean | null;
};

export type ModelGroup = {
  provider: string;
  kind: string;
  host: string;
  locality: Locality;
  isDefault: boolean;
  models: PickerModel[];
};

export const DEFAULT_PROVIDER_ID = "default";

/** The picker's "Авто": the server's router picks a model per message
 *  (mode, attachments, wording). ``""`` (older saved state) means the same. */
export const AUTO_MODEL = "auto";

export function isAutoModel(value: string | null | undefined): boolean {
  return !value || value === AUTO_MODEL;
}

/** Profiles that are not chat models (autocomplete, titles, embeddings). */
const UTILITY_ROLES = new Set(["fim", "autocomplete", "titles", "embedding", "embeddings"]);

// ── normalisation ────────────────────────────────────────────────────

function str(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function locality(value: unknown): Locality | null {
  return value === "local" || value === "cloud" ? value : null;
}

export function normalizeModelInfo(raw: unknown): ModelInfo | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  const key = str(r.key);
  const name = str(r.name) || key;
  if (!key && !name) return null;
  const ctx = Number(r.context_tokens ?? 0);
  return {
    key: key || name,
    name,
    role: str(r.role),
    context_tokens: Number.isFinite(ctx) ? ctx : 0,
    provider: str(r.provider) || null,
    locality: locality(r.locality),
  };
}

export function normalizeProviderInfo(raw: unknown): ProviderInfo | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, unknown>;
  const id = str(r.id);
  if (!id) return null;
  const out: ProviderInfo = {
    id,
    kind: str(r.kind, "openai_compat"),
    base_url: str(r.base_url),
    locality: locality(r.locality) ?? "local",
    auth_scheme: str(r.auth_scheme),
    key_source: str(r.key_source) || null,
    has_key: r.has_key === true,
    default: r.default === true,
    embeddings: r.embeddings === true,
    models: Array.isArray(r.models) ? r.models.filter((m): m is string => typeof m === "string") : [],
  };
  if (r.can_start_local === true) out.canStartLocal = true;
  if (r.active_model === null || typeof r.active_model === "string") out.activeModel = r.active_model;
  if (typeof r.healthy === "boolean") out.healthy = r.healthy;
  if (typeof r.error === "string" && r.error) out.error = r.error;
  return out;
}

export function normalizeAudioModels(raw: unknown): AudioModelsResult {
  const r = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const rows = Array.isArray(r.models) ? r.models : [];
  const models: AudioModelRow[] = [];
  for (const item of rows) {
    if (!item || typeof item !== "object") continue;
    const m = item as Record<string, unknown>;
    const name = str(m.name);
    if (!name) continue;
    const clip = Number(m.max_clip_s);
    models.push({
      key: str(m.key) || name,
      name,
      provider: str(m.provider),
      can_listen: m.can_listen === true,
      max_clip_s: m.max_clip_s != null && Number.isFinite(clip) ? clip : null,
      source: str(m.source),
    });
  }
  const result: AudioModelsResult = {
    models,
    transcribe_model: typeof r.transcribe_model === "string" && r.transcribe_model ? r.transcribe_model : null,
  };
  const stt = r.stt && typeof r.stt === "object" ? (r.stt as Record<string, unknown>) : null;
  if (stt && str(stt.engine)) result.stt = { engine: str(stt.engine), model: str(stt.model) };
  return result;
}

// ── grouping ─────────────────────────────────────────────────────────

/** ``http://127.0.0.1:11434/v1`` → ``127.0.0.1:11434``. */
export function providerHost(baseUrl: string): string {
  try {
    return new URL(baseUrl).host || baseUrl;
  } catch {
    return baseUrl;
  }
}

/** Tooltip for the "cloud" badge. */
export function cloudTooltip(host: string): string {
  const where = host ? ` to ${host}` : "";
  return `Cloud model — prompts, files and recordings are sent${where} and leave this machine.`;
}

export const LISTENS_TOOLTIP = "Can listen: voice messages reach this model as audio.";

function audioRowFor(
  rows: AudioModelRow[],
  candidates: { key?: string; name: string; provider: string },
): AudioModelRow | null {
  if (candidates.key) {
    const byKey = rows.find((r) => r.key === candidates.key);
    if (byKey) return byKey;
  }
  return (
    rows.find((r) => r.name === candidates.name && (!r.provider || r.provider === candidates.provider)) ??
    null
  );
}

/**
 * Group everything the user can pick by provider.
 *
 * - Profiles from ``/models`` keep their provider. A profile on the default
 *   provider is selected by its runtime name (what the picker always sent,
 *   so existing chats' ``last_model`` still match); a profile on any other
 *   provider by its key, which the router resolves unambiguously.
 * - Installed models from ``/inference/models`` that are not profiles go to
 *   the default provider (a bare model name is routed there); a registry
 *   entry for a profile only lends it its display name.
 * - The default provider comes first, then local ones, then cloud ones.
 */
export function buildModelGroups(input: {
  models: ModelInfo[];
  providers: ProviderInfo[];
  inference: InferenceModel[];
  audio: AudioModelRow[];
}): ModelGroup[] {
  const { providers, audio } = input;
  const defaultId =
    providers.find((p) => p.default)?.id ??
    (providers.some((p) => p.id === DEFAULT_PROVIDER_ID) ? DEFAULT_PROVIDER_ID : providers[0]?.id) ??
    DEFAULT_PROVIDER_ID;
  const byId = new Map(providers.map((p) => [p.id, p]));
  const groups = new Map<string, ModelGroup>();
  const groupFor = (providerId: string, fallbackLocality: Locality | null): ModelGroup => {
    let group = groups.get(providerId);
    if (!group) {
      const p = byId.get(providerId);
      group = {
        provider: providerId,
        kind: p?.kind ?? "",
        host: p ? providerHost(p.base_url) : "",
        locality: p?.locality ?? fallbackLocality ?? "local",
        isDefault: providerId === defaultId,
        models: [],
      };
      groups.set(providerId, group);
    }
    return group;
  };

  // Display names of registry entries, by runtime name.
  const displayNames = new Map<string, string>();
  for (const m of input.inference) {
    const runtime = m.runtime_model || m.key;
    if (m.display_name && m.display_name !== runtime && !displayNames.has(runtime)) {
      displayNames.set(runtime, m.display_name);
    }
  }

  const taken = new Set<string>();
  // Runtime names a bare name would resolve to a non-default profile.
  const pinnedNames = new Set(
    input.models.filter((m) => (m.provider || defaultId) !== defaultId).map((m) => m.name),
  );
  for (const m of input.models) {
    if (UTILITY_ROLES.has(m.role)) continue;
    const providerId = m.provider || defaultId;
    const onDefault = providerId === defaultId;
    // Profiles sharing a model (code / reasoning / vision on one Qwen) differ
    // in thinking level: the first is picked by name, the others by key.
    const byName = onDefault && !pinnedNames.has(m.name) && !taken.has(m.name);
    const id = byName ? m.name : m.key;
    if (taken.has(id)) continue;
    taken.add(id);
    const group = groupFor(providerId, m.locality);
    const display = onDefault ? displayNames.get(m.name) : undefined;
    const row = audioRowFor(audio, { key: m.key, name: m.name, provider: providerId });
    group.models.push({
      id,
      label: display ?? m.name,
      detail: display ? `${m.name} · ${m.key}` : m.key !== m.name ? m.key : m.role,
      runtimeName: m.name,
      aliases: [m.key, m.name].filter((a) => a !== id),
      provider: providerId,
      locality: group.locality,
      canListen: row ? row.can_listen : null,
    });
  }
  const knownNames = new Set(input.models.map((m) => m.name));
  for (const m of input.inference) {
    const runtime = m.runtime_model || m.key;
    if (!runtime || taken.has(runtime) || knownNames.has(runtime)) continue;
    taken.add(runtime);
    const group = groupFor(defaultId, null);
    const row = audioRowFor(audio, { name: runtime, provider: defaultId });
    group.models.push({
      id: runtime,
      label: m.display_name || runtime,
      detail: m.display_name && m.display_name !== runtime ? runtime : m.backend || "",
      runtimeName: runtime,
      aliases: m.key && m.key !== runtime ? [m.key] : [],
      provider: defaultId,
      locality: group.locality,
      canListen: row ? row.can_listen : null,
    });
  }

  const rank = (g: ModelGroup) => (g.isDefault ? 0 : g.locality === "local" ? 1 : 2);
  const order = new Map(providers.map((p, i) => [p.id, i]));
  return [...groups.values()].sort(
    (a, b) =>
      rank(a) - rank(b) ||
      (order.get(a.provider) ?? Number.MAX_SAFE_INTEGER) - (order.get(b.provider) ?? Number.MAX_SAFE_INTEGER) ||
      a.provider.localeCompare(b.provider),
  );
}

/** The row ``value`` selects (by id first, then by alias). */
export function findPickerModel(groups: ModelGroup[], value: string): PickerModel | null {
  if (!value) return null;
  for (const g of groups) for (const m of g.models) if (m.id === value) return m;
  for (const g of groups) for (const m of g.models) if (m.aliases.includes(value)) return m;
  return null;
}

/** Every pickable model in display order. */
export function flattenGroups(groups: ModelGroup[]): PickerModel[] {
  return groups.flatMap((g) => g.models);
}
