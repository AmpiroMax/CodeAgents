import { useEffect, useRef, useState, type ReactNode } from "react";
import { blockLabel, decoderBlocks, dimension, ffnBranch, neuronValue, streamKey, indexName, indexPage, parentLocation,
  type Architecture, type Branch, type Location, type MapSample } from "../lib/architectureMap";
import { ActivationInspector, LayerDistribution, rowStats } from "./ActivationInspector";
import { ArchitectureCanvas, DiagramNode as Node } from "./ArchitectureCanvas";
import "./ArchitectureMap.css";

function MapView({ samples, architecture, title, controls }: {
  samples: MapSample[]; architecture?: Architecture; title: string; controls: ReactNode;
}) {
  const [location, setLocation] = useState<Location>({});
  const [page, setPage] = useState(0);
  const [all, setAll] = useState(true);
  const paper = useRef<HTMLDivElement>(null);
  const [compact, setCompact] = useState(false);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setCompact(entry.contentRect.width < 460));
    if (paper.current) observer.observe(paper.current);
    return () => observer.disconnect();
  }, []);
  const [stream, setStream] = useState("");
  const [pinned, setPinned] = useState("");
  const { layer, branch, index } = location;
  const parents = useRef<{ key: string; page: number; all: boolean; stream: string; pinned: string }[]>([]);
  const go = (to: Location) => {
    const key = JSON.stringify(to);
    if (key === JSON.stringify(location)) return;
    const ancestor = parents.current.findIndex(p => p.key === key);
    if (ancestor >= 0) {
      const [previous] = parents.current.splice(ancestor);
      setPage(previous.page); setAll(previous.all); setStream(previous.stream); setPinned(previous.pinned);
    } else {
      // Switching directly between leaf neurons keeps their shared parent.
      if (index === undefined) parents.current.push({ key: JSON.stringify(location), page, all, stream, pinned });
      setPage(0); setAll(to.layer === undefined);
      if (to.layer !== layer || to.branch !== branch) { setStream(""); setPinned(""); }
    }
    setLocation(to);
  };
  const layerRows = layer === undefined ? samples : samples.filter(s => s.layer === layer);
  const branchRows = layerRows.filter(s => s.sample_kind === branch);
  const streams = new Map(branchRows.map(s => [streamKey(s), s]));
  const streamId = streams.has(stream) ? stream : branchRows.length ? streamKey(branchRows.at(-1)!) : "";
  const rows = branchRows.filter(s => streamKey(s) === streamId);
  const sampleKey = (s: MapSample) => JSON.stringify([s.seq ?? null, s.token_index, s.phase ?? null]);
  const pinnedIndex = rows.findIndex(s => sampleKey(s) === pinned);
  const sample = rows[pinnedIndex] ?? rows.at(-1);
  const visibleRows = pinnedIndex < 0 ? rows : rows.slice(0, pinnedIndex + 1);
  const counts = new Map<number, number>();
  for (const row of samples) counts.set(row.layer, (counts.get(row.layer) ?? 0) + 1);
  const indices = new Set<number>();
  for (const row of visibleRows) {
    if (row.sample_kind === "moe_router") row.expert_ids.forEach(n => indices.add(n));
    else {
      row.neurons.forEach(n => indices.add(n.index));
      const stats = rowStats(row);
      if (stats) for (const list of [stats.strongest, stats.weakest, stats.frequent, stats.rare])
        list.forEach(n => indices.add(n.index));
    }
  }
  const ffn = ffnBranch(architecture, layer,
    sample?.sample_kind === "ffn" ? [sample] : layerRows.filter(s => s.sample_kind === "ffn"));
  const branchName = (kind: Branch) => kind === "ffn" ? ffn.label : "Эксперты MoE";
  const width = layer === undefined ? architecture?.block_count : branch === "ffn"
    ? ffn.width : dimension(architecture, "expert_count", layer);
  const observed = layer === undefined ? new Set(counts.keys()) : indices;
  const grid = indexPage(all || !observed.size ? width : undefined, observed, page);
  const overview = layer === undefined;
  const gridVisible = overview || !!branch && index === undefined;
  const columns = compact ? 2 : 4;
  const frameLeft = compact ? 130 : 20;
  const slotWidth = compact ? 158 : 135;
  const gridBottom = 120 + Math.max(1, Math.ceil(grid.ids.length / columns)) * 43;
  const diagramHeight = gridVisible ? gridBottom + 74 : 280;
  const branchWidth = compact ? 154 : 172;
  const split = compact ? 85 : 118;
  const value = branch === "ffn" && sample && index !== undefined ? neuronValue(sample,index) : undefined;
  const selection = sample?.sample_kind === "moe_router" && index !== undefined
    ? sample.expert_ids.indexOf(index) : undefined;
  const layersWithMeasurements = counts.size;
  const jump = (input: HTMLInputElement) => {
    const raw = input.value, id = Number(raw);
    if (!/^\d+$/.test(raw) || !Number.isSafeInteger(id) || !(observed.has(id) || width != null && id < width)) {
      input.setCustomValidity("Введите индекс из размерности модели или доступных замеров.");
      input.reportValidity();
      return;
    }
    go(overview ? { layer: id } : { layer, branch, index: id });
  };
  const current = index !== undefined && branch ? indexName(branch, index) : branch ? branchName(branch)
    : overview ? "Архитектура модели" : blockLabel(architecture, layer!);
  const branchNode = (kind: Branch, x: number) => {
    const n = layerRows.filter(r => r.sample_kind === kind).length;
    return <Node x={x} y={140} width={branchWidth} label={branchName(kind)} note={n ? `${n} зам.` : "Нет замеров"}
      measured={n > 0} target={kind}/>;
  };
  const mtp = architecture?.nextn_predict_layers;
  const blocks = architecture?.block_count;
  const decoder = decoderBlocks(architecture);
  const loop = architecture?.loop;
  const dense = dimension(architecture, "expert_count", layer) === 0 && !layerRows.some(r => r.sample_kind === "moe_router");
  const facts = overview ? [["Физических блоков", blocks],
    ...(decoder != null ? [["Слоёв декодера", decoder]] : []), ...(mtp ? [["Блоков MTP", mtp]] : []),
    ...(loop && decoder != null ? [
      ["Проходы через слои " + loop.core_start + "–" + (loop.core_end - 1), loop.num_passes],
      ["Применений слоёв на токен", decoder + (loop.core_end - loop.core_start) * (loop.num_passes - 1)],
    ] : []),
    ...(architecture?.full_attention_interval ? [["Интервал полного внимания", architecture.full_attention_interval]] : []),
    ["Размерность", architecture?.embedding_length],
    ["Экспертов", architecture?.expert_count], ["Экспертов на токен", architecture?.expert_used_count]]
    : [["Голов внимания", dimension(architecture, "attention_head_count", layer)], ["KV-голов", dimension(architecture, "attention_head_count_kv", layer)],
      ["Ширина FFN", dimension(architecture, "feed_forward_length", layer)], ["Ширина FFN маршрутизируемого эксперта", dimension(architecture, "expert_feed_forward_length", layer)], ["Ширина FFN общего эксперта", dimension(architecture, "expert_shared_feed_forward_length", layer)]];
  return <section className="arch-map">
    <header className="arch-heading"><div><h3>{current}</h3><p>{title}{architecture?.arch && ` · ${architecture.arch}`}</p></div>{controls}</header>
    <nav className="arch-path" aria-label="Путь по архитектуре">
      <button aria-label="Назад по карте" disabled={overview} onClick={() => go(parentLocation(location))}>←</button>
      <button aria-current={overview ? "page" : undefined} onClick={() => go({})}>Модель</button>
      {!overview && <><i>›</i><button onClick={() => go({ layer })} aria-current={!branch ? "page" : undefined}>{blockLabel(architecture, layer!)}</button></>}
      {branch && <><i>›</i><button onClick={() => go({ layer, branch })} aria-current={index === undefined ? "page" : undefined}>{branchName(branch)}</button></>}
      {index !== undefined && branch && <><i>›</i><span>{indexName(branch, index)}</span></>}
    </nav>
    <div className="arch-columns"><div className="arch-paper" ref={paper}>
      <div className="arch-legend"><span>Есть замер</span><span>Нет наблюдения</span></div>
      <ArchitectureCanvas compact={compact} height={diagramHeight} locationKey={JSON.stringify(location)} enter={target => {
        if (overview) go({ layer: Number(target) });
        else if (target === "ffn" || target === "moe_router") go({ layer, branch: target });
        else go({ layer, branch, index: Number(target) });
      }} back={() => go(parentLocation(location))} canBack={!overview}>
        {gridVisible ? <>
          <path className="arch-wire" d={`M300 54 V78 M300 ${gridBottom} v26`}/>
          <Node x={202} y={18} width={196} label={overview ? "Вход · эмбеддинги" : branch === "ffn" ? "Строка активаций FFN" : "Маршрутизатор · top-k"}/>
          <rect className="arch-frame" x={frameLeft} y={77} width={600-2*frameLeft} height={gridBottom-77} rx={9}/>
          <text className="arch-caption" x={frameLeft+15} y="99">{overview ? "БЛОКИ МОДЕЛИ" : branch === "ffn" ? "КАНАЛЫ FFN" : "ЭКСПЕРТЫ"}</text>
          {grid.ids.map((id, i) => <Node key={id} x={frameLeft + 15 + i%columns*slotWidth} y={111 + Math.floor(i/columns)*43} width={slotWidth-12}
            label={overview ? blockLabel(architecture, id) : indexName(branch!, id)} measured={observed.has(id)}
            target={String(id)}/>)}
          {!grid.ids.length && <text className="arch-placeholder" x={300} y={140} textAnchor="middle">Количество и индексы неизвестны</text>}
          <Node x={202} y={gridBottom+26} width={196} label={overview ? "Выход · логиты" : branch === "ffn" ? "Выход FFN" : "Выход экспертов"}/>
        </> : !branch ? <>
          <path className="arch-wire" d={dense ? "M300 56 V76 M300 112 V140 M300 194 V232" : `M300 56 V76 M300 112 V125 H${300-split} V140 M300 125 H${300+split} V140 M${300-split} 194 V214 H${300+split} V194 M300 214 V232`}/>
          <Node x={202} y={20} width={196} label={blockLabel(architecture, layer!)} />
          <Node x={202} y={76} width={196} label="Смешивание токенов" />
          {branchNode("ffn",300 - branchWidth/2 - (dense ? 0 : split))}{!dense && branchNode("moe_router",300 + split - branchWidth/2)}
          <Node x={202} y={232} width={196} label="Выход слоя" />
        </> : <>
          <path className="arch-wire" d="M300 66 V116 M300 171 V218"/>
          <Node x={202} y={30} width={196} label={branchName(branch)}/>
          <Node x={192} y={116} width={216} label={indexName(branch, index!)}
            measured={indices.has(index!)}
            note={branch === "ffn" ? "Канал активации" : "ID в маршрутизаторе"} />
          <Node x={202} y={218} width={196} measured={value !== undefined || selection !== undefined}
            label={value !== undefined ? `x = ${Number(value.toPrecision(5))}` : selection !== undefined ? (selection < 0 ? "Вне top-k" : `Слот top-k · ${selection}`) : "Значение неизвестно"}/>
        </>}
      </ArchitectureCanvas>
      {gridVisible && <div className="arch-page">
        {width != null && observed.size > 0 && <select aria-label="Показать индексы" value={all ? "all" : "observed"} onChange={e => {setAll(e.target.value === "all"); setPage(0);}}>
          <option value="observed">С замерами</option><option value="all">Все по размерности</option></select>}
        {grid.total > 8 && <><form className="arch-jump" onSubmit={e => {
          e.preventDefault();
          const input = e.currentTarget.elements.namedItem("index");
          if (input instanceof HTMLInputElement) jump(input);
        }}><input type="number" required min={0} name="index" onInput={e => e.currentTarget.setCustomValidity("")} placeholder="Индекс" aria-label="Индекс узла"/>
          <button type="submit">Перейти</button></form><button aria-label="Предыдущие индексы" disabled={!grid.start} onClick={() => setPage(page - 1)}>←</button>
          <span>{grid.start+1}–{grid.start+grid.ids.length} из {grid.total}</span>
          <button aria-label="Следующие индексы" disabled={grid.start+8 >= grid.total} onClick={() => setPage(page + 1)}>→</button></>}
      </div>}
      <p className="arch-help">Приблизьте узел колесом или щипком, чтобы раскрыть его. Отдалите для возврата. Перетаскивание сдвигает схему. Клавиши + / −, стрелки, Home и Backspace управляют видом.</p>
    </div><aside className="arch-inspector" aria-label="Измерения">
      <h4>{branch ? "Измерения тензора" : "Наблюдаемое покрытие"}</h4>
      {!branch ? <>
        <div className="arch-metric"><b>{layerRows.length}</b><span>замеров{overview && ` · слоёв с замерами: ${layersWithMeasurements}`}</span></div>
        <LayerDistribution rows={layerRows} byLayer={overview}/>
        {!layerRows.length && <p className="arch-unknown">В этой области пока нет замеров.</p>}
        <dl className="arch-facts">{facts.map(([label,value]) => <div key={label}><dt>{label}</dt><dd>{value ?? "Неизвестно"}</dd></div>)}</dl>
        {architecture?.source && <small>Размеры из {architecture.source === "gguf_header" ? "заголовка GGUF" : architecture.source === "ollama_show+mlx_config" ? "Ollama /api/show и конфигурации MLX" : "Ollama /api/show"}</small>}
      </> : <>
        {streams.size > 1 && <label>Запрос и тензор<select value={streams.has(stream) ? stream : ""} onChange={e => {setStream(e.target.value);setPinned("");}}>
          <option value="">Последний поток</option>{[...streams].map(([key,s]) => <option key={key} value={key}>{s.runId} · {s.request_id || "ID запроса неизвестен"} · {s.tensor}</option>)}</select></label>}
        {!!rows.length && <label>Замер<select value={pinnedIndex >= 0 ? pinned : ""} onChange={e => { setPinned(e.target.value); if (e.target.value) setStream(streamId); }}>
          <option value="">Последний · автообновление</option>{rows.map((s,i) => <option key={i} value={sampleKey(s)}>#{s.seq ?? i+1} · токен {s.token_index}</option>)}</select></label>}
        {branch === "moe_router" && index !== undefined && <p className="arch-source">Ширина FFN эксперта · {dimension(architecture, "expert_feed_forward_length", layer) ?? "неизвестна"}<span>Маршрутизатор передаёт ID и слот. Активации нейронов внутри эксперта неизвестны.</span></p>}
        {rows.length > 1 && !sample?.request_id && <small>У старых замеров неизвестны границы запросов внутри запуска.</small>}
        <ActivationInspector rows={visibleRows} location={location} sample={sample} open={id => go({layer, branch, index: id})}/>
      </>}
    </aside></div>
  </section>;
}

export function ArchitectureMap({ samples, architecture, model, recordingControl }: {
  samples: MapSample[]; architecture?: Architecture; model?: string; recordingControl?: ReactNode;
}) {
  return <MapView title={model ?? architecture?.model ?? "Модель неизвестна"} samples={samples}
    architecture={architecture} controls={<div className="arch-controls">{recordingControl}</div>} />;
}
