import { useCallback, useEffect, useState } from "react";
import {
  fetchBudgetPreview,
  fetchHealth,
  fetchModes,
  fetchTools,
  listInferenceModels,
  subscribeMetrics,
  type BudgetPreview,
  type InferenceModel,
  type ToolsByMode,
} from "../lib/api";
import { hydrateModes } from "../lib/modeColors";

export type BackendInfo = {
  healthOk: boolean | null;
  serverVersion: string;
  models: InferenceModel[];
  /** Bumps after ``GET /modes`` hydrated the mode colours. */
  modesVersion: number;
  /** Models currently loaded into Ollama (from ``/metrics/stream``). */
  loadedOllamaModels: string[];
  toolsByMode: ToolsByMode | null;
  /** Re-read the installed models (after a download or delete). */
  refreshModels: () => void;
};

/**
 * The pre-v2 endpoints the shell still needs: health, models, mode colours,
 * the metrics stream (for the "loading…" model badge) and the tool list.
 * All skipped in mock mode.
 */
export function useBackendInfo(base: string, mock: boolean): BackendInfo {
  const [healthOk, setHealthOk] = useState<boolean | null>(mock ? true : null);
  const [serverVersion, setServerVersion] = useState(mock ? "mock" : "");
  const [models, setModels] = useState<InferenceModel[]>([]);
  const [modesVersion, setModesVersion] = useState(0);
  const [loadedOllamaModels, setLoadedOllamaModels] = useState<string[]>([]);
  const [toolsByMode, setToolsByMode] = useState<ToolsByMode | null>(null);
  const [modelsTick, setModelsTick] = useState(0);
  const refreshModels = useCallback(() => setModelsTick((n) => n + 1), []);

  useEffect(() => {
    if (mock) return;
    let cancelled = false;
    const ping = async () => {
      const info = await fetchHealth(base);
      if (cancelled) return;
      setHealthOk(info.ok);
      setServerVersion(info.version);
    };
    void ping();
    const handle = window.setInterval(() => void ping(), 20000);
    return () => {
      cancelled = true;
      window.clearInterval(handle);
    };
  }, [base, mock]);

  // Re-fetched when the backend comes (back) online.
  useEffect(() => {
    if (mock || healthOk === false) return;
    let cancelled = false;
    void listInferenceModels(base)
      .then((m) => {
        if (!cancelled) setModels(m);
      })
      .catch(() => undefined);
    void fetchModes(base).then((data) => {
      if (cancelled || !data) return;
      hydrateModes(data.modes);
      setModesVersion((v) => v + 1);
    });
    return () => {
      cancelled = true;
    };
  }, [base, healthOk, mock, modelsTick]);

  useEffect(() => {
    if (mock) return;
    return subscribeMetrics(base, (snap) => {
      const names = (snap.ollama_ps?.models || [])
        .map((m) => (m.name || m.model || "").trim())
        .filter(Boolean);
      setLoadedOllamaModels((cur) =>
        cur.length === names.length && cur.every((n, i) => n === names[i]) ? cur : names,
      );
    });
  }, [base, mock]);

  // Tool inventory for the palette; retry until the backend answers.
  useEffect(() => {
    if (toolsByMode || mock) return;
    let cancelled = false;
    const attempt = async () => {
      const data = await fetchTools(base);
      if (!cancelled && data) setToolsByMode(data);
    };
    void attempt();
    const handle = window.setInterval(() => void attempt(), 5000);
    return () => {
      cancelled = true;
      window.clearInterval(handle);
    };
  }, [base, mock, toolsByMode]);

  return {
    healthOk,
    serverVersion,
    models,
    modesVersion,
    loadedOllamaModels,
    toolsByMode,
    refreshModels,
  };
}

/** Token estimate for the status bar, debounced while typing. */
export function useBudgetPreview(
  base: string,
  mock: boolean,
  input: string,
  running: boolean,
): BudgetPreview | null {
  const [budget, setBudget] = useState<BudgetPreview | null>(null);
  useEffect(() => {
    if (mock) return;
    let cancelled = false;
    const handle = window.setTimeout(() => {
      void fetchBudgetPreview(base).then((b) => {
        if (!cancelled) setBudget(b);
      });
    }, 600);
    return () => {
      cancelled = true;
      window.clearTimeout(handle);
    };
  }, [base, input, mock, running]);
  return budget;
}
