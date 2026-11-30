import { useState } from "react";
import type { ReasoningOptions } from "../lib/sessionsApi";
import "./ReasoningPicker.css";

export type ReasoningPickerProps = {
  options: ReasoningOptions;
  effort: string | null;
  disabled: boolean;
  change: (effort: string | null) => void;
};

const EFFORT_LABELS: Record<string, string> = {
  none: "Выкл", on: "Вкл", minimal: "Минимальный", low: "Низкий", medium: "Средний",
  high: "Высокий", xhigh: "Очень высокий", max: "Максимальный", ultra: "Ультра",
};

export function ReasoningPicker({ options, effort, disabled, change }: ReasoningPickerProps) {
  const [draft, setDraft] = useState<number | null>(null);
  const effective = effort ?? options.default;
  const index = draft ?? Math.max(0, options.levels.indexOf(effective ?? ""));
  const level = draft === null ? effective : options.levels[draft];
  const label = level ? EFFORT_LABELS[level] ?? level : "По умолчанию";

  function commit(index: number) {
    setDraft(null);
    const next = options.levels[index];
    if (next && next !== effective) change(next === options.default ? null : next);
  }

  return (
    <div className="reasoning-picker" title={`Размышления · ${label}. Применяется со следующего запроса к модели, в том числе после вызова инструмента. Текущий ответ продолжается.`}>
      <span aria-hidden="true">Размышления</span>
      <input
        aria-label="Уровень размышлений"
        aria-valuetext={label}
        disabled={disabled}
        max={options.levels.length - 1}
        min={0}
        onChange={(event) => setDraft(event.currentTarget.valueAsNumber)}
        onBlur={() => { if (draft !== null) commit(draft); }}
        onKeyUp={() => { if (draft !== null) commit(draft); }}
        onPointerCancel={() => setDraft(null)}
        onPointerUp={(event) => commit(event.currentTarget.valueAsNumber)}
        step={1}
        type="range"
        value={index}
      />
      <output className="reasoning-picker-value">{label}</output>
      {effort !== null && <button aria-label="Вернуть уровень размышлений по умолчанию"
        className="icon-button" disabled={disabled} onClick={() => change(null)} type="button">↺</button>}
    </div>
  );
}
