import { useCallback, useEffect, useRef, useState } from "react";
import { listPlans, type Plan } from "../lib/api";

/**
 * Plans archive (palette) + the active plans of the open chat (banner).
 * ``refresh`` is stable and always filters for the chat open *now*, so it
 * can be called from stream callbacks without stale closures.
 */
export function usePlans(
  base: string,
  mock: boolean,
  activeChatId: string | null,
): { plans: Plan[]; allPlans: Plan[]; refresh: () => Promise<void> } {
  const [plans, setPlans] = useState<Plan[]>([]);
  const [allPlans, setAllPlans] = useState<Plan[]>([]);
  const chatRef = useRef(activeChatId);
  chatRef.current = activeChatId;

  const refresh = useCallback(async () => {
    if (mock) return;
    try {
      const full = await listPlans(base, { status: "all" });
      setAllPlans(full);
      const chatId = chatRef.current ?? "";
      setPlans(
        full.filter(
          (p) => (p.status === "draft" || p.status === "building") && p.chat_id === chatId,
        ),
      );
    } catch {
      setPlans([]);
      setAllPlans([]);
    }
  }, [base, mock]);

  useEffect(() => {
    void refresh();
  }, [activeChatId, refresh]);

  return { plans, allPlans, refresh };
}
