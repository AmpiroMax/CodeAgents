import { useEffect, useState } from "react";

type Capture = {
  supported: boolean; enabled: boolean; effective: boolean; reason_code: string | null;
  effective_layer: number | null; default_layer: number | null; layer_count: number | null;
  gguf_profiles: { key: string; name: string; matches_source_model?: boolean; device?: string }[];
};

type Changes = { enabled?: boolean; layer?: number | null };

async function requestCapture(base: string, chatId: string, model: string, changes?: Changes, signal?: AbortSignal) {
  const url = `${base}/chats/${encodeURIComponent(chatId)}/activation-capture?model=${encodeURIComponent(model)}`;
  const res = await fetch(url, changes
    ? { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes), signal }
    : { signal });
  if (!res.ok) throw new Error(`Не удалось обновить настройки записи (HTTP ${res.status}).`);
  return await res.json() as Capture;
}

export function ActivationCaptureControl({ base, chatId, model, onSelect, onUseModel }: {
  base: string; chatId: string; model: string; onSelect: (key: string) => void;
  onUseModel?: () => void;
}) {
  const [status, setStatus] = useState<Capture>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [revision, refresh] = useState(0);
  const [picked, setPicked] = useState("");
  const [layer, setLayer] = useState("");
  const returnKey = `codeagents.capture.return.${chatId}`;
  useEffect(() => {
    const abort = new AbortController();
    setStatus(undefined); setError(""); setPicked("");
    void requestCapture(base, chatId, model, undefined, abort.signal).then(s => {
      if (!abort.signal.aborted) {
        setStatus(s);
        setLayer(String(s.effective_layer ?? s.default_layer ?? 0));
      }
    }).catch(e => { if (!abort.signal.aborted) setError(String(e.message)); });
    return () => abort.abort();
  }, [base, chatId, model, revision]);

  const update = async (target: string, changes: Changes) => {
    if (busy) return;
    setBusy(true); setError("");
    try {
      const next = await requestCapture(base, chatId, target, changes);
      if (changes.enabled && !next.effective) throw new Error("Этот профиль сейчас не передаёт активации.");
      setStatus(next);
      setLayer(String(next.effective_layer ?? next.default_layer ?? 0));
      if (target !== model) {
        sessionStorage.setItem(returnKey, JSON.stringify([target, model]));
        onSelect(target);
      } else if (changes.enabled === false) {
        const previous: unknown = JSON.parse(sessionStorage.getItem(returnKey) || "null");
        sessionStorage.removeItem(returnKey);
        if (Array.isArray(previous) && previous[0] === model && typeof previous[1] === "string") onSelect(previous[1]);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally { setBusy(false); }
  };
  const profiles = status?.gguf_profiles ?? [];
  const target = picked || profiles.find(p => p.matches_source_model)?.key || "";
  const device = profiles.find(p => p.key === target)?.device;
  const unavailable = status?.reason_code === "runtime_unsupported" ? "Выбранный движок не передаёт активации." :
    status?.reason_code === "model_not_selected" ? "Для записи выбери конкретную модель." : "Запись для этой модели сейчас недоступна.";
  return <div className="capture-control">
    {error && <div role="alert">{error} <button type="button" onClick={() => refresh(n => n + 1)}>Повторить</button></div>}
    {!status && !error && <small role="status">Проверяем поддержку записи…</small>}
    {onUseModel ? <>
      {status && <small>{status.supported ? "Профиль поддерживает запись активаций." : unavailable}</small>}
      <button type="button" onClick={onUseModel}>Выбрать для следующего сообщения</button>
    </> : status && (status.supported ? <>
      <button type="button" aria-pressed={status.enabled} disabled={busy}
        onClick={() => void update(model, { enabled: !status.enabled })}>
        {status.enabled ? "Выключить запись" : "Включить запись активаций"}
      </button>
      <label>Подробно измерять слой <input type="number" min={0} max={status.layer_count ? status.layer_count - 1 : undefined}
        aria-label="Номер слоя для подробных замеров" value={layer} disabled={busy}
        onChange={e => setLayer(e.target.value)}/></label>
      {layer !== String(status.effective_layer ?? status.default_layer ?? 0) && <button type="button"
        disabled={busy || !/^\d+$/.test(layer) || (status.layer_count !== null && Number(layer) >= status.layer_count)}
        onClick={() => void update(model, { layer: Number(layer) })}>Применить слой</button>}
      {status.reason_code === "layer_out_of_range" && <small role="status">Выбери допустимый слой, чтобы запись работала.</small>}
      <small>Настройка действует со следующего запроса к модели. Запись может замедлить ответ.</small>
    </> : <>
      <small>{unavailable}</small>
      {profiles.length > 0 && <>
        <label>Модель для записи <select aria-label="Профиль GGUF для записи" value={target} disabled={busy}
          onChange={e => setPicked(e.target.value)}><option value="" disabled>Выбрать профиль</option>
          {profiles.map(p => <option key={p.key} value={p.key}>{p.name}</option>)}</select></label>
        <button type="button" disabled={busy || !target} onClick={() => void update(target, { enabled: true, layer: null })}>
          Выбрать профиль и включить запись
        </button>
        <small>Следующее сообщение пойдёт в выбранный GGUF через llama.cpp
          {device === "cpu" ? " на CPU" : device === "metal" ? " на Metal" : ""}.</small>
      </>}
    </>)}
  </div>;
}
