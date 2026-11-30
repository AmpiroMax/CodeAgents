import { useCallback, useEffect, useRef, useState } from "react";
import { listPlans, type Plan } from "../lib/api";
import type { SessionMode } from "../lib/sessionModes";

export function selectVisiblePlans(plans: Plan[], chatId: string | null, mode: SessionMode): Plan[] {
  if (!chatId || mode === "ask") return [];
  const kind = mode === "agent" ? "checklist" : "plan";
  const matching = plans.filter(p => p.chat_id === chatId && (p.kind ?? "plan") === kind);
  const active = matching.filter(p => p.status === "draft" || p.status === "building");
  if (active.length) return active;
  return matching.filter(p => p.status === "completed").slice(0, 1).filter(p => p.steps.length > 0);
}

/**
 * Saved history for the palette and the open chat's records for its current mode.
 * ``refresh`` is stable and always filters for the chat open *now*, so it
 * can be called from stream callbacks without stale closures.
 */
export function usePlans(
  base: string,
  mock: boolean,
  activeChatId: string | null,
  mode: SessionMode,
): { plans: Plan[]; allPlans: Plan[]; refresh: () => Promise<void> } {
  const [allPlans, setAllPlans] = useState<Plan[]>([]);
  const revision = useRef(0);
  const plans = selectVisiblePlans(allPlans, activeChatId, mode);

  const refresh = useCallback(async () => {
    if (mock) return;
    const request = ++revision.current;
    try {
      const full = await listPlans(base, { status: "all" });
      if (request === revision.current) setAllPlans(full);
    } catch {
      // Keep the last confirmed checklist while reconnecting.
    }
  }, [base, mock]);

  useEffect(() => {
    void refresh();
  }, [activeChatId, refresh]);

  return { plans, allPlans, refresh };
}
