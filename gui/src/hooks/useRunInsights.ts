import { useCallback, useMemo } from "react";
import type { WireChat } from "../lib/api";
import { AUTO_MODEL } from "../lib/models";
import {
  CONTINUE_PROMPT,
  lastRunOutcome,
  lastUserMessage,
  latestSlowNotice,
  turnStats,
  type RunOutcome,
  type TurnStats,
} from "../lib/runInsights";
import type { ChatRunState } from "../lib/runState";
import type { SessionsApi } from "../lib/sessionsApi";
import { isMissingEndpoint, submitTranscriptEdit } from "../lib/transcriptEdit";

export type RunInsights = {
  /** How the latest finished run ended (``null`` while one is active). */
  outcome: RunOutcome | null;
  /** Speed / context of the current or last turn (status line). */
  turn: TurnStats | null;
  /** The run's "generation slowed" notice, if it had one. */
  slowNotice: string | null;
};

/** Derived view of the open chat's run for the status line and banner. */
export function useRunInsights(run: ChatRunState | null, chat: WireChat | null): RunInsights {
  return useMemo(() => {
    const outcome = lastRunOutcome(run, chat?.meta);
    return {
      outcome,
      turn: turnStats(run, outcome),
      slowNotice: run && run.runId ? latestSlowNotice(run.items) : null,
    };
  }, [chat, run]);
}

export type RunActions = {
  /** «Повторить»: run the last user message again. */
  retryLast: () => Promise<void>;
  /** «Продолжить»: ask the agent to go on. */
  continueRun: () => Promise<void>;
  /** «Исправить расшифровку»: save the transcript, optionally run again. */
  submitTranscript: (req: {
    messageIndex: number;
    attachmentId: string | null;
    text: string;
    rerun: boolean;
  }) => Promise<void>;
};

/**
 * Re-running from the chat: the stop banner's buttons and the voice
 * transcript editor. ``onStarted`` marks the chat running and follows it
 * (the same as after ``POST /messages``); ``sendText`` is the composer's.
 */
export function useRunActions(opts: {
  api: SessionsApi;
  chatId: string | null;
  chat: WireChat | null;
  mode: string;
  model: string;
  reload: () => Promise<void>;
  onStarted: (chatId: string) => void;
  sendText: (text: string) => Promise<{ ok: boolean }>;
}): RunActions {
  const { api, chatId, chat, mode, model, reload, onStarted, sendText } = opts;
  const runModel = model || AUTO_MODEL;

  const retryLast = useCallback(async () => {
    if (!chatId) return;
    const last = lastUserMessage(chat?.messages ?? []);
    if (!last) throw new Error("Нет сообщения, которое можно повторить.");
    try {
      await api.rerunMessage(chatId, last.index, { mode, model: runModel });
    } catch (e) {
      // An older server without the rerun endpoint: send the text again.
      if (!isMissingEndpoint(e) || !last.text) throw e;
      await sendText(last.text);
      return;
    }
    onStarted(chatId);
    void reload();
  }, [api, chat, chatId, mode, onStarted, reload, runModel, sendText]);

  const continueRun = useCallback(async () => {
    await sendText(CONTINUE_PROMPT);
  }, [sendText]);

  const submitTranscript = useCallback<RunActions["submitTranscript"]>(
    async (req) => {
      if (!chatId) return;
      const started = await submitTranscriptEdit(
        { api, reload },
        { chatId, ...req, mode, model: runModel },
      );
      if (started) {
        onStarted(chatId);
        void reload();
      }
    },
    [api, chatId, mode, onStarted, reload, runModel],
  );

  return useMemo(
    () => ({ retryLast, continueRun, submitTranscript }),
    [continueRun, retryLast, submitTranscript],
  );
}
