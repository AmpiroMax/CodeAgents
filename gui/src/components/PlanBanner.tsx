import type { Plan } from "../lib/api";

const stepLabels = { pending: "Ожидает", in_progress: "В работе", done: "Готово", skipped: "Пропущено" };
const marks = { pending: "○", in_progress: "▶", done: "✓", skipped: "—" };

export function PlanBanner({ plans }: { plans: Plan[] }) {
  if (!plans.length) return null;
  return (
    <aside className="plan-banner" role="region"
      aria-label={plans[0].kind === "checklist" ? "Рабочие шаги" : "План работы"}>
      {plans.map((plan) => {
        const total = plan.steps.length;
        const done = plan.steps.filter(
          (s) => s.status === "done" || s.status === "skipped",
        ).length;
        return (
          <article className="plan-card" key={plan.id} data-status={plan.status}>
            <details open={plan.status !== "completed"}>
              <summary className="plan-card-summary">
                <span>{plan.title}</span><small>{done}/{total}</small>
              </summary>
              <ol className="plan-checklist">
                {plan.steps.map(step => (
                  <li key={step.n} data-status={step.status} aria-current={step.status === "in_progress" ? "step" : undefined}>
                    <span aria-label={stepLabels[step.status]} title={stepLabels[step.status]}>{marks[step.status]}</span>
                    <div>{step.title}{step.note && <small>{step.note}</small>}</div>
                  </li>
                ))}
              </ol>
            </details>
          </article>
        );
      })}
    </aside>
  );
}
