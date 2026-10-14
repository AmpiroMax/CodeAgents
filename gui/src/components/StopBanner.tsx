import { useState } from "react";
import {
  STOP_ACTION_LABELS,
  stopInfo,
  type RunOutcome,
  type StopAction,
  type StopInfo,
} from "../lib/runInsights";
import { rerunErrorText } from "../lib/transcriptEdit";
import "./RunInsights.css";

/** The banner itself (presentational). */
export function StopBannerView({
  info,
  busy,
  error,
  onAction,
  onDismiss,
}: {
  info: StopInfo;
  /** The action in flight, if any (its button shows progress). */
  busy: StopAction | null;
  error: string | null;
  onAction: (action: StopAction) => void;
  onDismiss: () => void;
}) {
  return (
    <section
      aria-live="polite"
      className={`stop-banner stop-banner-${info.tone}`}
      role={info.tone === "error" ? "alert" : "status"}
    >
      <div className="stop-banner-text">
        <strong className="stop-banner-title">{info.title}</strong>
        <span className="stop-banner-detail">{info.detail}</span>
        {error ? <span className="stop-banner-error">{error}</span> : null}
      </div>
      <div className="stop-banner-actions">
        {info.actions.map((action, i) => (
          <button
            className={i === 0 ? "primary" : undefined}
            disabled={busy !== null}
            key={action}
            onClick={() => onAction(action)}
            type="button"
          >
            {busy === action ? "…" : STOP_ACTION_LABELS[action]}
          </button>
        ))}
        <button
          aria-label="Скрыть"
          className="stop-banner-dismiss"
          onClick={onDismiss}
          title="Скрыть"
          type="button"
        >
          ×
        </button>
      </div>
    </section>
  );
}

/**
 * Inline banner after a run that did not simply complete (stalled, stuck,
 * step limit, error, cancelled): what happened and what to do next.
 * «Повторить» runs the last user message again, «Продолжить» asks the agent
 * to go on, «Сменить модель» opens the model picker.
 */
export function StopBanner({
  outcome,
  onRetry,
  onContinue,
  onSwitchModel,
}: {
  outcome: RunOutcome | null;
  onRetry: () => Promise<void>;
  onContinue: () => Promise<void>;
  onSwitchModel: () => void;
}) {
  const info = stopInfo(outcome);
  const key = outcome ? `${outcome.runId ?? ""}:${outcome.status}:${outcome.stopReason ?? ""}` : "";
  const [dismissed, setDismissed] = useState<string | null>(null);
  const [busy, setBusy] = useState<StopAction | null>(null);
  const [error, setError] = useState<{ key: string; text: string } | null>(null);
  if (!info || dismissed === key) return null;

  const run = async (action: StopAction) => {
    if (action === "switch_model") {
      onSwitchModel();
      return;
    }
    setBusy(action);
    setError(null);
    try {
      await (action === "retry" ? onRetry() : onContinue());
    } catch (e) {
      setError({ key, text: rerunErrorText(e) });
    } finally {
      setBusy(null);
    }
  };

  return (
    <StopBannerView
      busy={busy}
      error={error && error.key === key ? error.text : null}
      info={info}
      onAction={(action) => void run(action)}
      onDismiss={() => setDismissed(key)}
    />
  );
}
