import { useEffect, useRef, useState } from "react";
import { subscribeMetrics, type MetricsSnapshot } from "../lib/api";
import {
  fetchRuntimeModels, MAX_CONTEXT_TOKENS, MIN_CONTEXT_TOKENS, parseContextTokens,
  setRuntimeContext, unloadRuntimeModel,
  type MacTelemetry, type RuntimeContextUpdate, type RuntimeMetric, type RuntimeModels,
} from "../lib/runtimeTelemetry";

const formatInteger = new Intl.NumberFormat("ru");
const contextLimitSources = {
  codeagents: "Технический предел поля CodeAgents",
  provider: "Лимит в настройках провайдера Ollama",
  ollama_engine: "Ollama ограничивает окно размером из метаданных GGUF",
  model_metadata: "CodeAgents ограничивает запрос заявленным окном модели",
};

function contextTokens(value: number | null | undefined, unknown = "—"): string {
  return value == null ? unknown : formatInteger.format(value);
}

function metricValue(metric: RuntimeMetric, format: (value: number) => string): string {
  return metric.value == null ? "—" : `${metric.kind === "estimate" ? "≈ " : ""}${format(metric.value)}`;
}

function gib(value: number): string {
  return `${(value / 1024 ** 3).toFixed(2)} ГиБ`;
}

function ContextTokenForm({
  label, value, maximum, showMaximum, canReset, resetLabel, busy, save,
}: {
  label: string; value: number | null; maximum: number; showMaximum?: boolean;
  canReset: boolean; resetLabel: string; busy: boolean;
  save: (value: number | null) => Promise<boolean>;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const input = draft ?? (value?.toString() ?? "");
  const tokens = parseContextTokens(input, maximum);
  const canApply = !busy && tokens !== null && tokens !== value;
  async function apply(value: number | null) {
    if (await save(value)) setDraft(null);
  }
  return (
    <form className="inference-form" onSubmit={(event) => {
      event.preventDefault();
      if (canApply) void apply(tokens);
    }}>
      <label>
        {label}{" "}
        <input type="number" min={MIN_CONTEXT_TOKENS} max={maximum} step={1}
          title={`${contextTokens(MIN_CONTEXT_TOKENS)}–${contextTokens(maximum)} токенов`}
          aria-invalid={draft != null && draft !== "" && tokens === null}
          value={input} onChange={(event) => setDraft(event.currentTarget.value)} disabled={busy} />
      </label>
      {showMaximum ? <button className="ca-button" type="button" disabled={busy || maximum < MIN_CONTEXT_TOKENS}
        onClick={() => setDraft(String(maximum))}>Максимум</button> : null}
      <button className="ca-button" type="submit" disabled={!canApply}>Применить</button>
      <button aria-label={resetLabel} title={resetLabel} className="icon-button"
        type="button" onClick={() => void apply(null)} disabled={busy || !canReset}>↺</button>
    </form>
  );
}

export function RuntimeResources({
  base, model, liveModel, inputTokens, outputTokens, disabled, running,
}: {
  base: string; model: string; liveModel: string | null;
  inputTokens: number | undefined; outputTokens: number | undefined;
  disabled: boolean; running: boolean;
}) {
  const [snap, setSnap] = useState<MetricsSnapshot | null>(null);
  const [snapshot, setInventory] = useState<{ base: string; model: string; data: RuntimeModels } | null>(null);
  const inventory = snapshot?.base === base ? snapshot.data : undefined;
  const [working, setWorking] = useState(false);
  const [error, setError] = useState<{ base: string; model: string; message: string } | null>(null);
  const [refresh, setRefresh] = useState(0);
  const mutation = useRef(0);
  const selected = snapshot?.model === model ? inventory?.selected : undefined;
  const actualContext = selected?.context;
  const mac = (snap as (MetricsSnapshot & { mac?: MacTelemetry }) | null)?.mac;

  useEffect(() => {
    if (disabled) return;
    return subscribeMetrics(base, setSnap);
  }, [base, disabled]);

  useEffect(() => {
    if (disabled || working) return;
    const abort = new AbortController();
    const revision = mutation.current;
    let timer: number | undefined;
    async function poll() {
      try {
        const info = await fetchRuntimeModels(base, model, abort.signal);
        if (!abort.signal.aborted && revision === mutation.current) setInventory({ base, model, data: info });
      } catch {
        // The last available snapshot stays visible during a reconnect.
      } finally {
        if (!abort.signal.aborted && revision === mutation.current) {
          timer = window.setTimeout(() => void poll(), 1600);
        }
      }
    }
    void poll();
    return () => { abort.abort(); window.clearTimeout(timer); };
  }, [base, model, disabled, working, refresh]);

  useEffect(() => {
    setError(null);
  }, [base, model]);

  const saveContext = async (update: RuntimeContextUpdate) => {
    if (!selected?.key) return false;
    mutation.current++;
    setError(null);
    setWorking(true);
    try {
      const updated = await setRuntimeContext(base, selected.key, update);
      setInventory((current) => current?.base === base && current.model === model
        ? { base, model, data: { ...current.data, selected: updated } }
        : current);
      return true;
    } catch (e) {
      setError({ base, model, message: e instanceof Error ? e.message : String(e) });
      return false;
    } finally {
      setWorking(false);
      setRefresh((version) => version + 1);
    }
  };
  const unload = async (name: string, provider: string) => {
    mutation.current++;
    setError(null);
    setWorking(true);
    try {
      await unloadRuntimeModel(base, name, provider);
    } catch (e) {
      setError({ base, model, message: e instanceof Error ? e.message : String(e) });
    } finally {
      setWorking(false);
      setRefresh((version) => version + 1);
    }
  };

  const memory = selected?.memory && { ...selected.memory };
  const residentWindow = actualContext?.effective_tokens;
  const contextBytes = memory?.kv_cache.value;
  const sameModel = selected && liveModel
    && selected.model.replace(/:latest$/, "") === liveModel.replace(/:latest$/, "");
  if (memory && contextBytes && residentWindow && sameModel) {
    const bytesPerToken = contextBytes / residentWindow;
    for (const [key, count] of [["input", inputTokens], ["output", outputTokens]] as const) {
      if (memory[key].value == null && count != null) {
        memory[key] = {
          value: Math.round(Math.min(count, residentWindow) * bytesPerToken),
          kind: "estimate",
          source: "Доля KV-кэша по числу токенов одного окна",
        };
      }
    }
  }
  const allocated = memory?.total.value ?? 0;
  const weights = memory?.weights.value ?? 0;
  const kv = memory?.kv_cache.value ?? 0;
  const splitKnown = allocated > 0 && weights + kv > 0 && weights + kv <= allocated;
  const frequency = (mhz: number | null | undefined) => mhz == null ? "—" : `${Math.round(mhz)} МГц`;
  const thermal = mac?.thermal_state;
  const safeMax = actualContext?.safe_max_tokens ?? null;
  const absoluteMax = actualContext?.absolute_max_tokens ?? MAX_CONTEXT_TOKENS;
  const maxContext = Math.min(absoluteMax, safeMax ?? absoluteMax);
  const limitSource = actualContext?.absolute_max_source;
  const knownLimit = safeMax !== null || (limitSource != null && limitSource !== "codeagents");
  const contextBusy = disabled || working || actualContext?.busy === true
    || (selected?.active_requests ?? 0) > 0 || Boolean(running && sameModel);
  const llama = selected?.backend === "llama.cpp";

  return (
    <>
      <section className="inference-section">
        <h3>Окно модели, токены</h3>
        {actualContext ? <>
          <dl>
            <div className="inference-detail"><dt>Настроенное окно</dt><dd>{contextTokens(actualContext.requested_tokens)}</dd></div>
            {actualContext.next_request_tokens != null && actualContext.next_request_tokens !== actualContext.requested_tokens ? (
              <div className="inference-detail">
                <dt>{llama ? "При следующем запуске" : "Следующий запрос"}</dt>
                <dd>{contextTokens(actualContext.next_request_tokens)}</dd>
              </div>
            ) : null}
            <div className="inference-detail">
              {actualContext.source === "ollama_ps_mlx" ? (
                <dt title="Значение Ollama для MLX может быть мягким пределом">Окно Ollama (MLX)</dt>
              ) : <dt>Текущее окно движка</dt>}
              <dd>{contextTokens(actualContext.effective_tokens)}</dd>
            </div>
            <div className="inference-detail"><dt>Заявлено моделью</dt><dd>{contextTokens(actualContext.nominal_tokens)}</dd></div>
            {actualContext.engine_max_tokens != null ? <div className="inference-detail">
              <dt>Предел движка</dt><dd>{contextTokens(actualContext.engine_max_tokens)}</dd>
            </div> : null}
            {actualContext.editable ? <>
              <div className="inference-detail"><dt>По умолчанию</dt><dd>{contextTokens(actualContext.default_tokens)}</dd></div>
              <div className="inference-detail"><dt>Предел запроса</dt>
                <dd title={limitSource ? contextLimitSources[limitSource] : undefined}>
                  {contextTokens(absoluteMax)}
                  {limitSource === "codeagents" ? " (лимит поля)" : ""}
                </dd>
              </div>
              <div className="inference-detail"><dt>Предел по памяти</dt>
                <dd>{contextTokens(safeMax, "Не задан")}</dd>
              </div>
            </> : null}
          </dl>
          {actualContext.editable ? <>
            <ContextTokenForm key={JSON.stringify([base, model, "window"])}
              label="Размер контекста" value={actualContext.requested_tokens}
              maximum={maxContext} showMaximum={knownLimit} busy={contextBusy}
              canReset={actualContext.override_tokens != null} resetLabel="Вернуть размер окна по умолчанию"
              save={(value) => saveContext({ context_window: value })} />
            <ContextTokenForm key={JSON.stringify([base, model, "memory"])}
              label="Предел по памяти" value={safeMax} maximum={absoluteMax} busy={contextBusy}
              canReset={safeMax !== null} resetLabel="Снять предел по памяти"
              save={(value) => saveContext({ safe_max_tokens: value })} />
            <p className="inference-hint">
              Предел по памяти задаётся вручную.
              {llama ? " Размер слота изменится при следующем запуске сервера." : " Новые настройки окна применятся при следующем запросе к модели."}
            </p>
          </> : null}
        </> : <p className="inference-hint">Выбери конкретную модель.</p>}
      </section>
      <section className="inference-section">
        <h3>Память модели</h3>
        {splitKnown ? <div className="inference-bar" aria-label="Разделение памяти модели">
          <span className="weights" style={{ width: `${100 * weights / allocated}%` }} />
          <span className="kv" style={{ width: `${100 * kv / allocated}%` }} />
        </div> : null}
        <dl>
          {([
            ["total", "Всего в памяти"], ["weights", "Веса"], ["kv_cache", "KV-кэш"],
            ["input", "Входные токены, память"], ["output", "Выходные токены, память"],
          ] as const).map(([key, label]) => <div key={key} className={`inference-detail memory-${key}`}>
            <dt>{label}</dt><dd title={memory?.[key].source ?? undefined}>{memory ? metricValue(memory[key], gib) : "—"}</dd>
          </div>)}
          <div className="inference-detail"><dt>Активных параметров</dt><dd title={selected?.parameters.active.source ?? undefined}>
            {selected ? metricValue(selected.parameters.active, (x) => `${(x / 1e9).toFixed(2)}B`) : "—"}
            {selected?.parameters.total.value != null ? ` / ${(selected.parameters.total.value / 1e9).toFixed(2)}B` : ""}
          </dd></div>
        </dl>
        <p className="inference-hint">Вход и выход используют общий KV-кэш. — означает, что движок не сообщил значение.</p>
      </section>
      <section className="inference-section">
        <h3>Ноутбук</h3>
        <dl>
          <div className="inference-detail"><dt>CPU</dt><dd>{frequency(mac?.cpu_frequency_mhz)}</dd></div>
          <div className="inference-detail"><dt>GPU</dt><dd>{frequency(mac?.gpu_frequency_mhz)}</dd></div>
          <div className="inference-detail"><dt>Нагрев</dt><dd title={mac?.source ?? undefined}>{thermal ? ({
            nominal: "Норма", fair: "Повышен", serious: "Высокий", critical: "Критический",
          })[thermal] : "—"}</dd></div>
          <div className="inference-detail"><dt>Занято RAM</dt><dd>{snap ? `${snap.ram_used_percent.toFixed(1)}%` : "—"}</dd></div>
        </dl>
      </section>
      <section className="inference-section">
        <h3>Модели в памяти</h3>
        {inventory?.models.filter((m) => m.loaded).map((loaded) => (
          <div className="inference-loaded" key={`${loaded.provider}/${loaded.model}`}>
            <div><p title={loaded.model}>{loaded.model}</p>
              <small>{loaded.backend}{loaded.active_requests > 0 || loaded.context.busy
                ? " · выгрузка доступна после завершения запроса"
                : !loaded.can_unload ? " · движок не поддерживает выгрузку через приложение" : ""}</small></div>
            <button className="ca-button" type="button"
              disabled={disabled || working || !loaded.can_unload || loaded.active_requests > 0}
              onClick={() => void unload(loaded.model, loaded.provider)}
            >Выгрузить</button>
          </div>
        ))}
        {inventory && !inventory.models.some((m) => m.loaded) ? <p className="inference-hint">Доступные движки не сообщили о загруженных моделях.</p> : null}
        {error?.base === base && error.model === model ? <p role="alert" className="inference-error">{error.message}</p> : null}
      </section>
    </>
  );
}
