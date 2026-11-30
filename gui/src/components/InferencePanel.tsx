import { useEffect, useState } from "react";
import { slowNoticeText } from "../lib/runInsights";
import { rollingSpeed, TOKEN_WINDOWS, TOOL_SCHEMA_NAME_LIMIT, type ContextUsageRow } from "../lib/inferenceProgress";
import type { ChatRunState } from "../lib/runState";
import type { InferenceHistory } from "../lib/inferenceHistory";
import type { BudgetPreview } from "../lib/api";
import { RuntimeResources } from "./RuntimeResources";
import "./InferencePanel.css";

const integer = new Intl.NumberFormat("ru");
function number(value: number | null | undefined, places = 0): string {
  if (value == null || !Number.isFinite(value)) return "—";
  return places === 0 ? integer.format(value) : value.toFixed(places);
}

function Details({ caption, value }: { caption: string; value: string }) {
  return <div className="inference-detail"><dt>{caption}</dt><dd>{value}</dd></div>;
}

const INPUT_CATEGORIES = [
  ["user", "Сообщения пользователя", "#5095e3"],
  ["assistant", "Ответы ассистента", "#9f79e1"],
  ["reasoning", "Размышления ассистента", "#ce90be"],
  ["tool_schemas", "Схемы инструментов", "#e1a25a"],
  ["tool_calls", "Вызовы инструментов", "#c4ac73"],
  ["tool_results", "Результаты инструментов", "#c8bc78"],
  ["summary", "Сжатая история", "#5cb6a8"],
  ["system", "Инструкции и окружение", "#83a7a3"],
  ["attachments", "Вложения", "#8a9dc3"],
  ["overhead", "Разметка сообщений", "#7c818a"],
] as const;

function PromptBreakdown({ breakdown, change, names }: {
  breakdown: Record<string, number>;
  change: Record<string, number> | undefined;
  names?: string[];
}) {
  const total = Object.values(breakdown).reduce((sum, count) => sum + count, 0);
  if (total === 0) return null;
  return (
    <div className="prompt-breakdown">
      <h4>Состав входа <span>токены, оценка</span></h4>
      <div className="inference-bar" aria-label="Доли входного контекста">
        {INPUT_CATEGORIES.map(([key, name, color]) => breakdown[key] ? <span
          key={key} title={name} style={{ background: color, width: `${100 * breakdown[key] / total}%` }}
        /> : null)}
      </div>
      <dl>
        {INPUT_CATEGORIES.map(([key, name, color]) => breakdown[key] ? <div className="inference-detail" key={key}>
          <dt>{key === "tool_schemas" && names?.length ? <details className="prompt-tools">
            <summary>{name}</summary>
            <ul aria-label="Отправленные инструменты">
              {names.map((tool, index) => <li key={index}><code>{tool}</code></li>)}
            </ul>
            {names.length === TOOL_SCHEMA_NAME_LIMIT && <small>Показаны первые {TOOL_SCHEMA_NAME_LIMIT}</small>}
          </details> : <><i aria-hidden style={{ background: color }} />{name}</>}</dt>
          <dd>{number(breakdown[key])}{change?.[`new_${key}`] ? (
            <span className="prompt-new" title="Новые или изменённые элементы запроса"> +{number(change[`new_${key}`])}</span>
          ) : null}</dd>
        </div> : null)}
      </dl>
      {change && change.previous_tokens != null ? <dl className="prompt-change">
        <Details caption="Совпадающее начало" value={`≈ ${number(change.common_prefix_tokens)}`} />
        <Details caption="Добавлено и изменено" value={`≈ ${number(change.new_tokens)}`} />
        {change.first_changed_tool_schema_index != null && <Details
          caption="Первое отличие в списке инструментов"
          value={`№ ${change.first_changed_tool_schema_index + 1}${names?.[change.first_changed_tool_schema_index] ? " · " + names[change.first_changed_tool_schema_index] : ""}`}
        />}
        {change.first_changed_message_index != null && <Details
          caption="Первое отличие в сообщениях запроса" value={`№ ${change.first_changed_message_index + 1}`}
        />}
      </dl> : null}
      {change?.prefix_scope_changed === 1 && <p>Модель или параметры запроса изменились. Совпадение с прошлым входом не измерялось.</p>}
    </div>
  );
}

export function InferencePanel({
  run, usage, budget, running, model, pending, base, selectedModel, mock, inferenceHistory,
}: {
  run: ChatRunState | null | undefined;
  usage: ContextUsageRow | null;
  budget: BudgetPreview | null;
  running: boolean;
  model: string;
  pending: boolean;
  base: string;
  selectedModel: string;
  mock: boolean;
  inferenceHistory: InferenceHistory;
}) {
  const progress = running ? run?.progress : null;
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (!progress?.startedAt) return;
    setNow(Date.now());
    const tick = window.setInterval(() => setNow(Date.now()), 250);
    return () => window.clearInterval(tick);
  }, [progress?.startedAt]);

  const actualModel = progress?.model || model || run?.model || null;
  const actualWindow = usage?.context_window || 0;
  const contextWindow = progress?.window || actualWindow || budget?.context_window || 0;
  const input = progress?.input ?? usage?.prompt_tokens ?? budget?.estimated_next;
  const output = progress?.output ?? usage?.completion_tokens;
  const { usageHistory: history, inferenceNotices: notices } = inferenceHistory;
  const cacheSample = progress && actualModel
    ? history.slice().reverse().find((sample) => sample.model === actualModel && sample.usage.cached_prompt_tokens != null)?.usage
    : usage;
  const breakdown = progress ? progress.promptBreakdown : usage?.prompt_breakdown;
  const change = progress ? progress.promptChange : usage?.prompt_change;
  const toolTiming = progress ?? usage;
  const inputPercent = contextWindow ? Math.min(100, (input ?? 0) * 100 / contextWindow) : 0;
  const outputPercent = contextWindow ? Math.min(100 - inputPercent, (output ?? 0) * 100 / contextWindow) : 0;
  const status = pending ? "Ждёт подтверждения" : ({
    preparing: "Подготовка модели",
    waiting: "Ожидание первого токена",
    decoding: "Генерация",
  }[progress?.phase ?? "waiting"]);
  const estimate = progress || usage?.estimated ? "≈ " : "";

  return (
    <aside aria-label="Инференс" className="inference-panel">
      <div className="inference-scroll">
        <section className="inference-section">
          <p className="inference-model" title={actualModel ?? undefined}>{actualModel || "Модель не выбрана"}</p>
          {running ? <p className="inference-phase">
            {progress || pending ? status : "Подготовка запроса или вызов инструмента"}
            {progress && !pending ? ` · ${number(Math.max(0, now - progress.startedAt) / 1000, 1)} с` : ""}
          </p> : null}
          <h3>Контекст</h3>
          <div className="inference-bar" aria-label="Занятость контекста">
            <span className="input" style={{ width: `${inputPercent}%` }} />
            <span className="output" style={{ width: `${outputPercent}%` }} />
          </div>
          <dl>
            <Details caption="Окно, токены" value={number(contextWindow || null)} />
            <Details caption="Вход · синий" value={`${estimate}${number(input)}`} />
            <Details caption="Выход · фиолетовый" value={`${estimate}${number(output)}`} />
            <Details caption={progress ? "KV-кэш · прошлый замер" : "Прочитано из KV-кэша"} value={number(cacheSample?.cached_prompt_tokens)} />
            <Details caption={progress ? "Заново · прошлый замер" : "Обработано заново"} value={number(cacheSample?.prompt_processed_tokens)} />
          </dl>
          {breakdown ? <PromptBreakdown breakdown={breakdown} change={change}
            names={progress ? progress.toolSchemaNames : usage?.tool_schema_names} /> : null}
        </section>

        <section className="inference-section">
          <h3>Скорость <span>ток/с</span></h3>
          <table className="inference-rates">
            <thead><tr><th scope="col">Токены</th><th scope="col">Чтение</th><th scope="col">Генерация</th></tr></thead>
            <tbody>{TOKEN_WINDOWS.map((count) => {
              const live = progress?.rates[String(count)];
              return <tr key={count}>
                <th scope="row">{number(count)}</th>
                <td>{number(rollingSpeed(history, actualModel, count, "input"), 1)}</td>
                <td>{live != null ? `≈ ${number(live, 1)}` :
                  number(rollingSpeed(history, actualModel, count, "output"), 1)}</td>
              </tr>;
            })}</tbody>
          </table>
          <p className="inference-hint">Чтение учитывает обработанные токены. Знак ≈ обозначает оценку по стриму.</p>
          <dl>
            <Details caption="Последнее чтение, ток/с" value={number(usage?.prompt_tokens_per_second, 1)} />
            <Details caption="Последняя генерация, ток/с" value={number(usage?.tokens_per_second, 1)} />
          </dl>
        </section>

        <section className="inference-section">
          <h3>Задержка последнего запроса</h3>
          <dl>
            <Details caption="Подготовка движка, с" value={number(usage?.model_prepare_seconds, 2)} />
            <Details caption="Подготовка контекста, с" value={number(usage?.context_fit_seconds, 2)} />
            <Details caption="Загрузка модели, с" value={number(usage?.model_load_seconds, 2)} />
            <Details caption="Чтение контекста, с" value={number(usage?.prefill_seconds, 2)} />
            <Details caption="До первого токена, с" value={number(usage?.first_token_seconds, 2)} />
            <Details caption="До видимого текста, с" value={number(usage?.first_text_seconds, 2)} />
            <Details
              caption={toolTiming?.first_tool_event_only ? "До первого события вызова, с" : "До начала вызова инструмента, с"}
              value={number(toolTiming?.first_tool_seconds, 3)}
            />
            <Details caption="Весь запрос, с" value={number(usage?.request_seconds, 2)} />
          </dl>
        </section>

        <RuntimeResources
          base={base}
          model={selectedModel}
          liveModel={actualModel}
          inputTokens={input}
          outputTokens={output}
          disabled={mock}
          running={running}
        />

        {notices.length > 0 ? <section className="inference-section">
          <h3>События движка</h3>
          <ol className="inference-notices">{notices.slice(-12).reverse().map((notice, i) =>
            <li key={`${i}-${notice}`}>{slowNoticeText(notice)}</li>,
          )}</ol>
        </section> : null}
      </div>
    </aside>
  );
}
