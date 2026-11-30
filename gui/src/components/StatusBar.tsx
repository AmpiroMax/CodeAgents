import type { CSSProperties } from "react";
import type { BudgetPreview, ContextUsage } from "../lib/api";
import { normalizeMode } from "../lib/sessionModes";
import { MODE_COLORS } from "../lib/modeColors";
import {
  contextFill,
  formatRate,
  formatTokens,
  slowNoticeText,
  type TurnStats,
} from "../lib/runInsights";
import "./RunInsights.css";

/** "3.1.0" → "v3.1.0"; non-numeric builds (e.g. "mock") are shown as-is. */
export function versionLabel(version: string | undefined): string {
  if (!version) return "v?";
  return /^\d/.test(version) ? `v${version}` : version;
}

export function StatusBar({
  streaming,
  usage,
  model,
  healthOk,
  streamingMode,
  serverVersion,
  modelLoading,
  budget,
  turn = null,
  slowNotice = null,
}: {
  streaming: boolean;
  usage: ContextUsage | null;
  model?: string;
  healthOk: boolean | null;
  /** Predicted token count for the *next* turn (Phase 2.A.5).
   *  Polled via GET /budget/preview while the user is typing. */
  budget?: BudgetPreview | null;
  /** Mode the *outgoing* user message was sent under. The progress dots
   *  paint themselves in that colour so switching modes mid-response
   *  doesn't recolour the bar that belongs to the previous turn. */
  streamingMode?: string;
  /** Backend build version, surfaced in place of "api ready". */
  serverVersion?: string;
  /** When true, the badge next to the model name shows "loading…" — used
   *  while Ollama is pulling the model into VRAM/unified memory and isn't
   *  yet listed in ``/api/ps``. Driven by the metrics stream. */
  modelLoading?: boolean;
  /** The current (or last) turn: the model that answered, its speed and
   *  how full the context is (``context_usage`` / ``meta.last_run``). */
  turn?: TurnStats | null;
  /** The run's "generation slowed" notice (throttling, swap). */
  slowNotice?: string | null;
}) {
  const dotsStyle: CSSProperties | undefined =
    streamingMode
      ? ({ "--mode-accent": MODE_COLORS[normalizeMode(streamingMode)] } as CSSProperties)
      : undefined;
  const ctxWindow =
    (turn?.total || usage?.context_window || budget?.context_window || 0) || 0;
  const used =
    (turn?.used ||
      usage?.total_tokens ||
      usage?.prompt_tokens ||
      budget?.last_prompt_tokens ||
      0) || 0;
  const nextEst = budget?.estimated_next || 0;
  const showTokens = ctxWindow > 0 && (used > 0 || nextEst > 0);
  const shown = used || nextEst;
  const fill = contextFill(shown, ctxWindow);
  const warn = ctxWindow > 0 && Math.max(used, nextEst) > ctxWindow * 0.85;
  const contextTitle = [
    `Контекст: ${shown.toLocaleString("ru-RU")} из ${ctxWindow.toLocaleString("ru-RU")} токенов (${Math.round(fill * 100)}%)`,
    nextEst ? `Следующий запрос ≈ ${nextEst.toLocaleString("ru-RU")}` : null,
  ]
    .filter(Boolean)
    .join("\n");
  const rate = formatRate(turn?.tokensPerSecond);
  const prefill = formatRate(turn?.promptTokensPerSecond);
  const turnModel = turn?.model && turn.model !== model ? turn.model : null;
  const showTurn = !!(rate || turnModel || slowNotice || turn?.firstTokenSeconds != null);
  const turnTitle = [
    turn?.model ? `Модель: ${turn.model}` : null,
    turn?.firstTokenSeconds != null ? `Первый токен запроса модели: ${turn.firstTokenSeconds.toFixed(2)} с` : null,
    rate ? `Генерация: ${rate} ток/с` : null,
    prefill ? `Чтение промпта: ${prefill} ток/с` : null,
    turn ? (turn.live ? "Текущий запуск" : "Последний запуск") : null,
    slowNotice ? slowNoticeText(slowNotice) : null,
  ]
    .filter(Boolean)
    .join("\n");
  return (
    <div className="status-bar" role="status" aria-live="polite">
      <div className="status-bar-left">
        {streaming ? (
          <div
            className="status-progress"
            aria-label="generating"
            style={dotsStyle}
          >
            <span className="dot dot-1" />
            <span className="dot dot-2" />
            <span className="dot dot-3" />
            <span className="dot dot-4" />
            <span className="dot dot-5" />
          </div>
        ) : (
          <span className={`status-dot ${healthOk === false ? "off" : ""}`}>
            {healthOk === null
              ? "checking…"
              : healthOk
                ? versionLabel(serverVersion)
                : "api offline"}
          </span>
        )}
      </div>
      <div className="status-bar-right">
        {model ? (
          <span className="status-model">
            model: {model}
            {modelLoading ? " · loading…" : ""}
          </span>
        ) : null}
        {showTurn ? (
          <span className="turn-stats" title={turnTitle}>
            {turnModel ? <span className="turn-model">{turnModel}</span> : null}
            {rate ? (
              <span className={`turn-rate${slowNotice ? " slow" : ""}`}>{rate} ток/с</span>
            ) : null}
            {turn?.firstTokenSeconds != null ? <span>TTFT {turn.firstTokenSeconds.toFixed(1)} с</span> : null}
            {slowNotice ? <span className="slow-tag">медленно</span> : null}
          </span>
        ) : null}
        {showTokens ? (
          <span className={`status-context ${warn ? "warn" : ""}`} title={contextTitle}>
            <span aria-hidden className="ctx-meter">
              <span className="ctx-meter-fill" style={{ width: `${Math.round(fill * 100)}%` }} />
            </span>
            {formatTokens(shown)} / {formatTokens(ctxWindow)}
          </span>
        ) : null}
      </div>
    </div>
  );
}
