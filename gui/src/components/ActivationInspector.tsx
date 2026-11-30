import { useState } from "react";
import type { ActivationRowStats } from "../lib/activationSample";
import { neuronValue, visibleHistogram, type Location, type MapSample } from "../lib/architectureMap";

export function rowStats(sample: MapSample | undefined) {
  return sample?.sample_kind === "ffn" ? sample.row_stats : undefined;
}
const number = (v: number) => Number(v.toPrecision(4)).toString();

function Bars({ items, label }: { items: { label: string; count: number }[]; label: string }) {
  const peak = Math.max(1, ...items.map(item => item.count));
  if (!items.length) return null;
  return <figure className="arch-figure"><figcaption>{label}</figcaption>
    <svg role="img" aria-label={label} viewBox="0 0 240 74" preserveAspectRatio="none">
      <path className="arch-axis" d="M0 70 H240" />
      {items.map((v, i) => {
        const w = 240 / items.length, h = 62 * v.count / peak, bar = Math.min(18, w * 0.84);
        return <rect key={i} className="arch-bar" x={w * (i + 0.5) - bar/2} y={69 - h} width={bar} height={h}>
          <title>{v.label} · {v.count}</title></rect>;
      })}
    </svg><div className="arch-axis-label"><span>{items[0].label}{items.length > 1 && ` … ${items.at(-1)?.label}`}</span><span>Макс. {peak}</span></div>
  </figure>;
}

function RankTable({ stats, open }: { stats: ActivationRowStats; open: (id: number) => void }) {
  const [rank, setRank] = useState<"strongest" | "weakest" | "frequent" | "rare">("strongest");
  return <div className="arch-ranks">
    <label title="Сигнал сильный, когда его модуль строго выше среднеквадратичного значения (RMS) своей строки.">Рейтинг по {stats.rows} строкам запроса
      <select value={rank} onChange={e => setRank(e.target.value as typeof rank)}>
        <option value="strongest">Наибольшее среднее |x|</option><option value="weakest">Наименьшее среднее |x|</option>
        <option value="frequent">Чаще дают сильный сигнал</option><option value="rare">Реже дают сильный сигнал</option>
      </select>
    </label>
    <table><thead><tr><th>Нейрон</th><th>Среднее |x|</th><th title="Доля строк, где |x| строго выше RMS этой строки">Сильный сигнал</th></tr></thead>
      <tbody>{stats[rank].map(s => <tr key={s.index}><td><button onClick={() => open(s.index)}>№ {s.index}</button></td>
        <td title={String(s.mean_abs)}>{number(s.mean_abs)}</td><td>{number(100 * s.strong_fraction)}%</td></tr>)}</tbody></table>
  </div>;
}

function Trace({ samples, location }: { samples: MapSample[]; location: Location }) {
  const id = location.index;
  if (id === undefined) return null;
  const points = samples.map(s => s.sample_kind === "ffn" ? neuronValue(s, id) :
    Number(s.expert_ids.includes(id)));
  const known = points.filter((v): v is number => v !== undefined);
  if (!known.length) return null;
  const min = Math.min(0, ...known), max = Math.max(0, ...known), span = max - min || 1;
  // Historical captures without request IDs can restart the token count mid-stream.
  const byToken = !!samples[0].request_id;
  const positions = samples.map((s, i) => byToken ? s.token_index : i + 1);
  const first = Math.min(...positions), last = Math.max(...positions);
  const x = (i: number) => last === first ? 120 : 6 + 228 * (positions[i] - first) / (last - first);
  const y = (v: number) => 62 - 54 * (v - min) / span;
  const title = location.branch === "ffn" ? "Активация нейрона по замерам" : "Выбор эксперта по замерам · 0 / 1";
  return <figure className="arch-figure"><figcaption>{title}</figcaption>
    <svg viewBox="0 0 240 70" role="img" aria-label={title}>
      <path className="arch-axis" d={`M0 ${y(0)} H240`} />
      {points.map((v, i) => v === undefined ? null : <g key={i}>
        {byToken && i > 0 && positions[i] === positions[i-1]+1 && points[i-1] !== undefined &&
          <line className="arch-trace" x1={x(i-1)} x2={x(i)} y1={y(points[i-1]!)} y2={y(v)}/>}
        <circle cx={x(i)} cy={y(v)} r="2.5"><title>Токен {samples[i].token_index} · {String(v)}{samples[i].marker && ` · ${samples[i].marker}`}</title></circle></g>)}
    </svg><div className="arch-axis-label"><span>{byToken ? "Токены" : "Замеры"} {first}–{last}</span><span>y ∈ [{number(min)}, {number(max)}]</span></div>
  </figure>;
}

export function ActivationInspector({ rows, sample, location, open }: {
  rows: MapSample[]; sample?: MapSample; location: Location; open: (id: number) => void;
}) {
  if (!sample) return <p className="arch-unknown">Для этого участка нет переданных замеров.</p>;
  const stats = rowStats(sample);
  const id = location.index;
  return <>
    <p className="arch-source"><b>{sample.tensor}</b><span>Токен {sample.token_index}{sample.phase && ` · ${sample.phase}`}{sample.marker && ` · ${sample.marker}`}</span></p>
    {id !== undefined && <>
      <div className="arch-reading">{sample.sample_kind === "ffn"
        ? String(neuronValue(sample, id) ?? "Значение не передано")
        : sample.expert_ids.includes(id) ? "Выбран" : "Не выбран"}</div>
      <Trace samples={rows} location={location} />
    </>}
    {sample.sample_kind === "ffn" ? <>
      {(() => {
        const h = stats?.histogram ?? visibleHistogram(sample.neurons.map(n => n.value));
        return <Bars label={stats ? `Распределение |x| · вся строка (${stats.width})` : `Распределение |x| · переданные каналы (${sample.neurons.length})`}
          items={h.counts.map((count, i) => ({ label: `${number(h.edges[i])}–${number(h.edges[i+1])}`, count }))} />;
      })()}
      {stats && <RankTable stats={stats} open={open}/>}
      <details><summary>Переданные значения ({sample.neurons.length})</summary>
        <table><thead><tr><th>Нейрон</th><th>Активация</th></tr></thead><tbody>
          {sample.neurons.map((n,i) => <tr key={i}><td><button onClick={() => open(n.index)}>№ {n.index}</button></td><td>{String(n.value)}</td></tr>)}
        </tbody></table></details>
    </> : <>
      {(() => {
        const counts = new Map<number, number>();
        for (const row of rows) if (row.sample_kind === "moe_router")
          for (const index of new Set(row.expert_ids)) counts.set(index, (counts.get(index) ?? 0) + 1);
        const items = [...counts].sort((a,b) => b[1]-a[1] || a[0]-b[0]).slice(0,12);
        return <Bars label={`Число выборов · до 12 экспертов · ${rows.length} зам.`} items={items.map(([index,count]) => ({label: `E${index}`, count}))}/>;
      })()}
      <table><caption>Выбор маршрутизатора</caption><thead><tr><th>Слот</th><th>ID выбранного эксперта</th></tr></thead>
        <tbody>{sample.expert_ids.map((index,slot) => <tr key={slot}><td>{slot}</td><td><button onClick={() => open(index)}>{index}</button></td></tr>)}</tbody></table>
    </>}
  </>;
}

export function LayerDistribution({ rows, byLayer }: { rows: MapSample[]; byLayer: boolean }) {
  const counts = new Map<string, number>();
  for (const row of rows) {
    const key = byLayer ? String(row.layer) : row.sample_kind === "ffn" ? "FFN" : "MoE";
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  const items = [...counts].sort((a,b) => byLayer ? Number(a[0])-Number(b[0]) : a[0].localeCompare(b[0]));
  return <Bars label={byLayer ? "Замеры по наблюдаемым слоям" : "Замеры по типу тензора"}
    items={items.map(([key, count]) => ({ label: byLayer ? `L${key}` : key, count }))}/>;
}
