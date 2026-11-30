import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { loadPlanHistory, type Plan, type PlanVersion } from "../lib/api";

const stepStatus = { pending: "Ожидает", in_progress: "В работе", done: "Готово", skipped: "Пропущено" };
const planStatus = { draft: "Черновик", building: "В работе", completed: "Завершён", rejected: "Отклонён" };
const actionLabel = { created: "План создан", edited: "План изменён", rejected: "План отклонён",
  from_message: "Из сообщения агента", baseline: "Сохранённое состояние", step: "Шаг обновлён" };
const dateTime = new Intl.DateTimeFormat("ru-RU", { dateStyle: "short", timeStyle: "medium" });

function versionLabel(version: PlanVersion, number: number) {
  const { snapshot, action } = version;
  const step = snapshot.steps.find(s => s.n === version.step_n);
  const label = step ? `${step.title} · ${stepStatus[step.status]}` : actionLabel[action];
  const time = Date.parse(snapshot.updated_at);
  return [`№${number}`, Number.isFinite(time) ? dateTime.format(time) : "", label].filter(Boolean).join(" · ");
}

export function PlanViewer({ base, plan, onClose }: { base: string; plan: Plan; onClose: () => void }) {
  const [versions, setVersions] = useState<PlanVersion[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    loadPlanHistory(base, plan.id, controller.signal).then(rows => {
      if (!controller.signal.aborted) {
        setVersions(rows);
        setError("");
      }
    }).catch(e => { if (!controller.signal.aborted) setError(String(e)); });
    return () => controller.abort();
  }, [base, plan.id, plan.updated_at]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const shown = selected === null ? plan : versions[selected]?.snapshot ?? plan;
  const isChecklist = (shown.kind ?? plan.kind) === "checklist";
  const done = shown.steps.filter(s => s.status === "done" || s.status === "skipped").length;
  return (
    <div className="plan-viewer-backdrop" onClick={onClose}>
      <div className="plan-viewer" onClick={e => e.stopPropagation()} role="dialog" aria-label={shown.title}>
        <header className="plan-viewer-header">
          <div>
            <div className="plan-viewer-title">{shown.title}</div>
            <div className="plan-viewer-meta">{planStatus[shown.status]} · {done}/{shown.steps.length}</div>
          </div>
          <button className="plan-viewer-close" onClick={onClose} type="button" aria-label="Закрыть">esc</button>
        </header>
        <div className="plan-viewer-body md">
          <label className="field">
            <span className="field-label">{isChecklist ? "История рабочих шагов" : "История плана"}</span>
            <select className="field-input" value={selected ?? "latest"} onChange={e =>
              setSelected(e.target.value === "latest" ? null : Number(e.target.value))}>
              <option value="latest">{isChecklist ? "Текущие шаги" : "Текущий план"}</option>
              {versions.map((v, i) => <option key={i} value={i}>{versionLabel(v, i + 1)}</option>).reverse()}
            </select>
          </label>
          {error && <div role="alert" className="plan-viewer-error">Не удалось загрузить историю. {error}</div>}
          {shown.summary && <ReactMarkdown remarkPlugins={[remarkGfm]}>{shown.summary}</ReactMarkdown>}
          <ol>{shown.steps.map(step => (
            <li key={step.n}>
              <strong>{step.title}</strong> · {stepStatus[step.status]}
              {step.detail && <ReactMarkdown remarkPlugins={[remarkGfm]}>{step.detail}</ReactMarkdown>}
              {step.note && <blockquote>{step.note}</blockquote>}
            </li>
          ))}</ol>
        </div>
      </div>
    </div>
  );
}
