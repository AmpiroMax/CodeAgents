import { useMemo, useState } from "react";
import { CAPTURE_SCOPE } from "../lib/activationSample";
import { eventLabels } from "../lib/observedEvents";
import { HISTORY_LIMIT, summarizeSamples, type SampleHistory, type SampleLink } from "../lib/sampleHistory";

const EMPTY: SampleHistory["entries"] = [];

function boundary(event: SampleLink["nearest"]) {
  if (!event) return "Нет последующего события в окне";
  const label = event.kind === "thought" ? (event.to === "answer" ? "Мысль → ответ" : "Мысль → вызов")
    : [eventLabels[event.outcome], event.tool].filter(Boolean).join(" · ");
  return `#${event.seq} ${label}`;
}

function fraction(count: number, total: number) {
  return total ? `${count}/${total}` : "0/0 · нет данных";
}

export function SampleStatistics({ entries = EMPTY }: { entries?: SampleHistory["entries"] }) {
  const { groups, links, covered, outcomes } = useMemo(() => summarizeSamples(entries), [entries]);
  const [order, setOrder] = useState<"error" | "success">("error");
  return <section className="obs-statistics">
    <h3>Вызовы с замерами</h3>
    <p className="obs-note">Учитываются последние {HISTORY_LIMIT} записей этого чата из сохранённой истории и текущего стрима. {CAPTURE_SCOPE} Частоты рассчитаны по замерам, попавшим в это окно.</p>
    <dl className="obs-stats">
      <div><dt>Перед ошибкой</dt><dd>{fraction(covered.error, outcomes.error)}</dd></div>
      <div><dt>Перед успехом</dt><dd>{fraction(covered.success, outcomes.success)}</dd></div>
    </dl>
    <p className="obs-note">Числитель — результаты с предшествующим замером выбранной модели, знаменатель — все явные результаты этого исхода по чату в окне. Отказы и неоднозначные результаты исключены из сравнения.</p>

    <h3>Частота по замерам</h3>
    {groups.size ? <>
      <label className="obs-select">Сначала наиболее частые
        <select value={order} onChange={(e) => setOrder(e.target.value === "error" ? "error" : "success")}>
          <option value="error">Перед ошибками</option><option value="success">Перед успешными вызовами</option>
        </select>
      </label>
      <p className="obs-note">В каждой колонке — число замеров с индексом / число непустых замеров того же тензора и слоя перед этим исходом. Для FFN учитывается присутствие координаты при любом значении, включая ноль.</p>
      {Array.from(groups, ([key, group]) => {
        const { sample, total } = group;
        const rows = [...group.indices].sort(([a, x], [b, y]) => y[order] - x[order] || a - b);
        return <table className="obs-values" key={key}>
          <caption>{sample.model || `Запуск ${sample.run}`} · слой {sample.layer} · {sample.tensor}</caption>
          <thead><tr><th>{sample.measured === "ffn" ? "Координата FFN" : "ID эксперта MoE"}</th><th>Перед ошибкой</th><th>Перед успехом</th></tr></thead>
          <tbody>{rows.map(([id, counts]) => <tr key={id}><td>{id}</td>
            <td>{fraction(counts.error, total.error)}</td><td>{fraction(counts.success, total.success)}</td></tr>)}</tbody>
        </table>;
      })}
    </> : <p className="obs-empty">Нет замеров с известным последующим исходом вызова.</p>}

    <h3>Замеры по порядку событий</h3>
    <p className="obs-note">Первая связь ведёт к ближайшему переходу из размышления в ответ или вызов, либо к результату инструмента. Для сравнения берётся первый последующий результат до перехода мысли в ответ. Разрыв стрима, повтор запроса и конец запуска прерывают поиск. Порядок событий не устанавливает причину ошибки.</p>
    {links.length ? <ol className="obs-links" aria-label="Замеры, сначала новые">
      {links.map(({ sample, nearest, result }) => <li key={`${sample.run}-${sample.seq}`}>
        <strong>#{sample.seq} · {sample.tensor} · слой {sample.layer} · токен {sample.token}</strong>
        <small>Запуск {sample.run}</small>
        <span>→ {boundary(nearest)}</span>
        {result && result !== nearest && <span>Следующий результат · {boundary(result)}</span>}
      </li>)}
    </ol> : <p className="obs-empty">В доступном стриме нет замеров с порядковым номером.</p>}
  </section>;
}
