import { useEffect, useState } from "react";
import { fetchRunningCount, runningSummary } from "../lib/backgroundApi";
import "./BackgroundTasks.css";

const POLL_MS = 15_000;

/** Header pill with the number of running jobs + agent processes; opens
 *  «Фоновые задачи». Hidden while nothing runs (the palette always works). */
export function BackgroundIndicator({
  base,
  onOpen,
  disabled = false,
  refreshKey = 0,
}: {
  base: string;
  onOpen: () => void;
  disabled?: boolean;
  /** Bump to re-count now (e.g. when the panel closes). */
  refreshKey?: number;
}) {
  const [count, setCount] = useState({ jobs: 0, processes: 0 });

  useEffect(() => {
    if (disabled) return;
    let cancelled = false;
    const tick = () => {
      if (typeof document !== "undefined" && document.hidden) return;
      void fetchRunningCount(base).then((c) => {
        if (!cancelled) setCount(c);
      });
    };
    tick();
    const timer = window.setInterval(tick, POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [base, disabled, refreshKey]);

  const total = count.jobs + count.processes;
  if (disabled || total === 0) return null;
  const summary = runningSummary(count.jobs, count.processes);
  return (
    <button aria-label={`Фоновые задачи: ${summary}`} className="bg-indicator" onClick={onOpen} title={summary} type="button">
      <span aria-hidden className="bg-indicator-dot" />
      {total}
    </button>
  );
}
