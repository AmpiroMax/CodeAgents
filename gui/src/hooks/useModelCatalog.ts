import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { InferenceModel } from "../lib/api";
import {
  decideAudio,
  findAudioRow,
  type AudioDecision,
  type AudioModelRow,
  type AudioModelsResult,
} from "../lib/audio";
import { buildModelGroups, type ModelGroup, type ModelInfo, type ProviderInfo } from "../lib/models";
import type { SessionsApi } from "../lib/sessionsApi";

export type ModelCatalog = {
  groups: ModelGroup[];
  providers: ProviderInfo[];
  /** ``GET /audio/models`` (all models); ``null`` until loaded or on old backends. */
  audio: AudioModelsResult | null;
  /** What the mic should do for the selected model. */
  decision: AudioDecision;
  refresh: () => void;
};

/** The router's model when a message names none (``POST /messages`` without ``model``). */
const DEFAULT_TASK = "general";
const CAPS_TTL_MS = 5 * 60 * 1000;

/**
 * Models by provider for the picker (``/models`` + ``/providers`` +
 * ``/inference/models``), and who can listen (``/audio/models``). Loaded
 * once the backend answers; ``/audio/models?model=…`` is asked for a
 * selected model the catalog does not cover.
 */
export function useModelCatalog(
  api: SessionsApi,
  opts: { healthOk: boolean | null; inference: InferenceModel[]; model: string },
): ModelCatalog {
  const { healthOk, inference, model } = opts;
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [audio, setAudio] = useState<AudioModelsResult | null>(null);
  const [extraCaps, setExtraCaps] = useState<Record<string, AudioModelRow | null>>({});
  const [version, setVersion] = useState(0);
  const fetchedAt = useRef(new Map<string, number>());

  useEffect(() => {
    if (healthOk === false) return;
    let cancelled = false;
    void api
      .listModels()
      .then((m) => !cancelled && setModels(m))
      .catch(() => undefined);
    void api
      .listProviders(false)
      .then((p) => !cancelled && setProviders(p))
      .catch(() => undefined);
    void api
      .audioModels()
      .then((a) => !cancelled && setAudio(a))
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [api, healthOk, version]);

  const lookup = model || DEFAULT_TASK;
  const fromCatalog = audio ? findAudioRow(audio.models, lookup) : null;
  useEffect(() => {
    if (!audio || fromCatalog || healthOk === false) return;
    const last = fetchedAt.current.get(lookup);
    if (last !== undefined && Date.now() - last < CAPS_TTL_MS) return;
    fetchedAt.current.set(lookup, Date.now());
    // Results are keyed by model, so a late answer can't land on another one.
    void api
      .audioModels(lookup)
      .then((r) => setExtraCaps((cur) => ({ ...cur, [lookup]: r.models[0] ?? null })))
      .catch(() => {
        fetchedAt.current.delete(lookup);
      });
  }, [api, audio, fromCatalog, healthOk, lookup]);

  const caps = fromCatalog ?? extraCaps[lookup] ?? null;
  const decision = useMemo(() => decideAudio({ model, caps, catalog: audio }), [audio, caps, model]);
  const groups = useMemo(
    () => buildModelGroups({ models, providers, inference, audio: audio?.models ?? [] }),
    [audio, inference, models, providers],
  );
  const refresh = useCallback(() => {
    fetchedAt.current.clear();
    setExtraCaps({});
    setVersion((v) => v + 1);
  }, []);

  return { groups, providers, audio, decision, refresh };
}
