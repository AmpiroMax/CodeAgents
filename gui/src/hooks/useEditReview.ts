import { createContext, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  decideEdit,
  editIdsOf,
  fetchEditStatuses,
  type EditInfo,
} from "../lib/editReview";
import type { TimelineItem } from "../lib/timeline";

export type EditReview = {
  statuses: Record<string, EditInfo>;
  busy: ReadonlySet<string>;
  errors: Record<string, string>;
  decide: (editId: string, decision: "accept" | "reject") => void;
};

/** Read by the diff cards; absent (null) → cards show no buttons. */
export const EditReviewContext = createContext<EditReview | null>(null);

/**
 * Status of every edit shown in the open chat, plus accept/reject actions.
 * Statuses are re-read when new edit cards appear and when a run settles.
 */
export function useEditReview(
  base: string,
  chatId: string | null,
  items: TimelineItem[],
  opts: { disabled?: boolean; refreshKey?: unknown } = {},
): EditReview | null {
  const { disabled = false, refreshKey } = opts;
  const [statuses, setStatuses] = useState<Record<string, EditInfo>>({});
  const [busy, setBusy] = useState<ReadonlySet<string>>(() => new Set());
  const [errors, setErrors] = useState<Record<string, string>>({});
  const ids = useMemo(() => editIdsOf(items), [items]);
  const idsKey = ids.join(",");
  const chatRef = useRef(chatId);
  chatRef.current = chatId;

  useEffect(() => {
    setStatuses({});
    setErrors({});
  }, [chatId]);

  useEffect(() => {
    if (disabled || !chatId || !idsKey) return;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      void fetchEditStatuses(base, chatId, idsKey.split(","))
        .then((rows) => {
          if (!cancelled) setStatuses((cur) => ({ ...cur, ...rows }));
        })
        .catch(() => undefined);
    }, 250);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [base, chatId, disabled, idsKey, refreshKey]);

  const decide = useCallback(
    (editId: string, decision: "accept" | "reject") => {
      const chat = chatRef.current;
      if (!chat) return;
      setBusy((cur) => new Set(cur).add(editId));
      setErrors((cur) => {
        if (!(editId in cur)) return cur;
        const next = { ...cur };
        delete next[editId];
        return next;
      });
      void decideEdit(base, chat, editId, decision)
        .then((row) => setStatuses((cur) => ({ ...cur, [editId]: row })))
        .catch((e: unknown) => {
          setErrors((cur) => ({ ...cur, [editId]: e instanceof Error ? e.message : String(e) }));
        })
        .finally(() =>
          setBusy((cur) => {
            const next = new Set(cur);
            next.delete(editId);
            return next;
          }),
        );
    },
    [base],
  );

  return useMemo(
    () => (disabled || !chatId ? null : { statuses, busy, errors, decide }),
    [busy, chatId, decide, disabled, errors, statuses],
  );
}
