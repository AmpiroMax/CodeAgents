import { useEffect, useMemo, useState, type ReactNode } from "react";
import type { WireChat } from "../lib/api";
import { type ActivationSample } from "../lib/activationSample";
import { modelGroup, type MapSample } from "../lib/architectureMap";
import { isAutoModel, type ModelGroup } from "../lib/models";
import { eventLabels, observedTurns, type ObservedTurn } from "../lib/observedEvents";
import { outcomeFromMeta } from "../lib/runInsights";
import { fetchRuntimeModels, type RuntimeModel } from "../lib/runtimeTelemetry";
import { mergeSampleHistory, readSampleArchive, type SampleHistory } from "../lib/sampleHistory";
import { SampleStatistics } from "./SampleStatistics";
import { ArchitectureMap } from "./ArchitectureMap";
import { ActivationCaptureControl } from "./ActivationCaptureControl";
import "./ObservationWidget.css";

function EventHistory({ turns }: { turns: ObservedTurn[] }) {
  const [selected, setSelected] = useState(-1);
  const index = selected >= 0 && selected < turns.length ? selected : turns.length - 1;
  const turn = turns[index];
  if (!turn) return <p className="obs-empty">В этом чате пока нет сохранённых размышлений, ответов или вызовов.</p>;
  const { events } = turn;
  const errors = events.flatMap((event, i) => {
    if (event.kind !== "error" && event.kind !== "rejected") return [];
    const first = event.linkedStep ? event.linkedStep - 1 : i - 1;
    const steps = [first, i, i + 1].filter((step) => step >= 0 && step < events.length);
    return [steps.map((step) => {
      const item = events[step];
      return `${step + 1}. ${eventLabels[item.kind]}${item.name ? ` · ${item.name}` : ""}`;
    }).join(" → ")];
  });
  return <>
    <label className="obs-select">Фрагмент истории
      <select value={index} onChange={(e) => setSelected(Number(e.target.value))}>
        {turns.map((item, i) => <option key={i} value={i}>{i + 1} · {item.title || "Без текста запроса"}</option>)}
      </select>
    </label>
    <dl className="obs-stats">
      <div><dt>Мысль → ответ</dt><dd>{turn.toAnswer}</dd></div>
      <div><dt>Мысль → вызов</dt><dd>{turn.toCall}</dd></div>
      <div><dt>Ошибки и отказы</dt><dd>{errors.length}</dd></div>
    </dl>
    {errors.length > 0 && <details className="obs-errors">
      <summary>Последовательности с ошибками и отказами ({errors.length})</summary>
      <ul>{errors.map((sequence) => <li key={sequence}>{sequence}</li>)}</ul>
    </details>}
    <h3>Порядок событий</h3>
    <p className="obs-note">Переходы считаются между соседними блоками сохранённой истории. Соседство с ошибкой само по себе не устанавливает её причину.</p>
    <ol className="obs-events" key={index}>
      {events.map((event, i) => {
        const label = eventLabels[event.kind];
        const link = event.linkedStep;
        return <li key={i} data-kind={event.kind}>
          <span className="obs-step">{i + 1}</span>
          <details>
            <summary><strong>{label}</strong> {event.name && <code>{event.name}</code>}
              {event.kind === "call" ? <small>{link ? `→ шаг ${link} · ${eventLabels[events[link - 1].kind]}` : "Исход неизвестен"}</small>
                : link ? <small>Вызов на шаге {link}</small> : null}
              {event.exitCode !== undefined && <small>exit_code {event.exitCode}</small>}
              {event.pipelineCodes && <small>Этапы [{event.pipelineCodes.join(", ")}]
                {event.pipelineCodes.includes(141) && " · 141 может означать SIGPIPE"}</small>}
            </summary>
            <pre>{event.detail || "Пустое содержимое"}</pre>
          </details>
        </li>;
      })}
    </ol>
  </>;
}

const EMPTY_SAMPLES: ActivationSample[] = [];

export function ObservationWidget({ chat, chatId, samples = EMPTY_SAMPLES, history, settled, base,
  chatModel, resolvedModel, modelGroups, onSelectModel }: {
  chat: WireChat | null;
  chatId: string | null;
  base?: string;
  chatModel: string;
  resolvedModel?: string;
  modelGroups: ModelGroup[];
  onSelectModel: (model: string) => void;
  samples?: ActivationSample[];
  history?: SampleHistory;
  settled: boolean;
}) {
  const [view, setView] = useState<"history" | "samples" | "stats">("history");
  const [selection, setSelection] = useState("");
  const turns = useMemo(() => observedTurns(chat?.messages ?? []), [chat?.messages]);
  const archived = useMemo(() => readSampleArchive(chat?.meta?.observation_history), [chat?.meta?.observation_history]);
  const entries = useMemo(() => mergeSampleHistory(archived, history, settled), [archived, history, settled]);
  const stored = useMemo(() => entries.flatMap(row => row.kind === "sample"
    ? [{ ...row.measurement, runId: row.run, model: row.model }] : []), [entries]);
  const lastRun = useMemo(() => outcomeFromMeta(chat?.meta), [chat?.meta]);
  const picked = useMemo(() => modelGroups.flatMap(group => group.models), [modelGroups]);
  const resolved = (name?: string | null) => {
    if (!name || picked.some(model => model.id === name)) return name;
    const aliases = picked.filter(model => model.aliases.includes(name));
    return aliases.length === 1 ? aliases[0].id : name;
  };
  const groupOf = (sample: { model?: string | null; runId?: string }) =>
    modelGroup({ model: resolved(sample.model), runId: sample.runId });
  const measurements: MapSample[] = stored.length || archived.length ? stored : samples;
  const options = new Map(picked.map(model =>
    [modelGroup({ model: model.id }), { model: model.id, label: model.label }]));
  const addOption = (sample: { model?: string | null; runId?: string }) => {
    const id = groupOf(sample);
    if (!options.has(id)) options.set(id, { model: resolved(sample.model) ?? "",
      label: sample.model || `Модель неизвестна · ${sample.runId ?? "без ID запуска"}` });
    return id;
  };
  for (const sample of measurements) addOption(sample);
  const current = isAutoModel(chatModel) ? resolvedModel : chatModel;
  const currentOption = current ? addOption({ model: current }) : "";
  const selected = options.has(selection) ? selection : currentOption
    || (measurements.length ? groupOf(measurements.at(-1)!) : "");
  const target = options.get(selected);
  const source = view === "history" ? undefined : target?.model;
  const [metadata, setMetadata] = useState<{ base: string; source: string; row: RuntimeModel | null }>();
  useEffect(() => {
    if (base === undefined || !source) return;
    const abort = new AbortController();
    void fetchRuntimeModels(base, source, abort.signal).then(({ selected: row }) => {
      if (!abort.signal.aborted) setMetadata({ base, source, row: row?.key === source || row?.model === source ? row : null });
    }).catch(() => {
      if (!abort.signal.aborted) setMetadata({ base, source, row: null });
    });
    return () => abort.abort();
  }, [base, source]);
  const row = metadata?.source === source && metadata?.base === base ? metadata?.row : undefined;
  const selectForChat = (model: string) => {
    setSelection("");
    onSelectModel(model);
  };
  const selectedEntries = entries.filter(item => item.kind !== "sample"
    || groupOf({ model: item.model, runId: item.run }) === selected);
  let recordingControl: ReactNode;
  if (view === "samples" && base !== undefined) {
    if (!chatId) recordingControl = <small>Для записи открой чат.</small>;
    else if (!target || source) {
      const switching = source && (isAutoModel(chatModel) || source !== resolved(chatModel));
      const captureModel = switching ? source : chatModel;
      recordingControl = <ActivationCaptureControl key={JSON.stringify([chatId, captureModel, !!switching])}
        base={base} chatId={chatId} model={captureModel} onSelect={selectForChat}
        onUseModel={switching ? () => selectForChat(source) : undefined} />;
    }
  }
  return <div className="obs-widget">
    <div className="obs-toolbar">
      <div className="obs-switch" role="group" aria-label="Источник наблюдений">
        <button type="button" aria-pressed={view === "history"} onClick={() => setView("history")}>События чата</button>
        <button type="button" aria-pressed={view === "samples"} onClick={() => setView("samples")}>Активации</button>
        <button type="button" aria-pressed={view === "stats"} onClick={() => setView("stats")}>Статистика</button>
      </div>
    </div>
    {view !== "history" && options.size > 0 && <label className="obs-select obs-model">
      Модель наблюдений
      <select value={selected} onChange={(e) => setSelection(e.target.value)}>
        {!selected && <option value="" disabled>Выбрать модель</option>}
        {[...options].map(([id, option]) => <option key={id} value={id}>{option.label}</option>)}
      </select>
    </label>}
    {view === "history" ? <>
      {lastRun?.status === "error" && <p className="obs-run-error">
        <strong>Ошибка последнего запуска</strong> {lastRun.errorMessage || lastRun.stopReason}
      </p>}
      <EventHistory turns={turns} />
    </> : view === "stats" ? <>
      {source && <section className="obs-weight-stats">
        <h3>Веса модели</h3>
        {source && base !== undefined && row === undefined ? <p role="status">Читаем метаданные модели…</p> :
          <dl className="arch-facts">
            <div><dt>Размер файла GGUF</dt><dd>{row?.weight_file?.value == null ? "Неизвестно" :
              `${row.weight_file.value.toLocaleString("ru-RU")} байт`}</dd></div>
          </dl>}
        <p className="obs-note">Распределение значений весов недоступно.</p>
      </section>}
      {selectedEntries.some(item => item.kind === "sample") ? <SampleStatistics entries={selectedEntries} /> :
        <p className="obs-empty">Для выбранной модели в чате пока нет замеров с порядковым номером.</p>}
    </> : <ArchitectureMap key={selected} model={target?.label}
      architecture={row?.architecture && { ...row.architecture, model: row.model }}
      samples={selected ? measurements.filter(sample => groupOf(sample) === selected) : []}
      recordingControl={recordingControl} />}
  </div>;
}
