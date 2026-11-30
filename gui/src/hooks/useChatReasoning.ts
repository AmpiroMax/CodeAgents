import { useCallback, useEffect, useState } from "react";
import type { WireChat } from "../lib/api";
import { isAutoModel } from "../lib/models";
import type { ReasoningOptions, SessionsApi } from "../lib/sessionsApi";

export function useChatReasoning(
  api: SessionsApi,
  model: string,
  draftKey: string,
  chatId: string | null,
  chat: WireChat | null,
  catalogRevision: unknown,
  reload: () => Promise<void>,
  onError: (key: string, message: string | null) => void,
) {
  const [result, setResult] = useState<{ model: string; options: ReasoningOptions } | null>(null);
  const [drafts, setDrafts] = useState<Record<string, string | null>>({});
  const [pending, setPending] = useState<Record<string, string | null>>({});

  useEffect(() => {
    setResult(null);
    if (isAutoModel(model)) return;
    const controller = new AbortController();
    void api.reasoningOptions(model, controller.signal).then((options) => {
      if (!controller.signal.aborted) setResult({ model, options });
    }).catch(() => undefined);
    return () => controller.abort();
  }, [api, model, catalogRevision]);

  const options = result?.model === model ? result.options : null;
  const key = options?.key;
  const slot = JSON.stringify([draftKey, key]);
  const saving = Object.prototype.hasOwnProperty.call(pending, slot);
  const preferences = chat?.meta?.reasoning_effort as Record<string, unknown> | undefined;
  const raw = chatId ? (saving ? pending[slot] : key && preferences?.[key]) : drafts[slot];
  const effort = typeof raw === "string" && options?.levels.includes(raw) ? raw : null;

  const clearDraft = useCallback(() => {
    setDrafts((current) => {
      const next = { ...current };
      delete next[slot];
      return next;
    });
  }, [slot]);

  async function change(next: string | null) {
    if (!key || (next !== null && !options?.levels.includes(next))) return;
    if (!chatId) {
      setDrafts((current) => ({ ...current, [slot]: next }));
      return;
    }
    onError(draftKey, null);
    setPending((current) => ({ ...current, [slot]: next }));
    try {
      await api.setReasoningEffort(chatId, model, next);
      await reload();
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      onError(draftKey, `Couldn't save reasoning effort. ${message}`);
    } finally {
      setPending((current) => {
        const nextPending = { ...current };
        delete nextPending[slot];
        return nextPending;
      });
    }
  }

  return {
    effort,
    clearDraft,
    control: options?.levels.length ? { options, effort, disabled: saving || (!!chatId && !chat), change } : null,
  };
}
