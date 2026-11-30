import type { WireMessage } from "./api";

export type ObservationKind = "thinking" | "answer" | "call" | "result" | "success" | "error" | "rejected";
export const eventLabels: Record<ObservationKind, string> = {
  thinking: "Размышление", answer: "Ответ", call: "Вызов", result: "Результат",
  success: "Успешно", error: "Ошибка", rejected: "Отклонено",
};

type Observation = {
  kind: ObservationKind;
  detail: string;
  name?: string;
  // One-based position of the corresponding call or result in this turn.
  linkedStep?: number;
  exitCode?: number;
  pipelineCodes?: number[];
};

export type ObservedTurn = {
  title: string;
  events: Observation[];
  toAnswer: number;
  toCall: number;
};

export function resultFields(text: string, tool: string | undefined): Pick<Observation, "kind" | "exitCode" | "pipelineCodes"> {
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    return { kind: "result" };
  }
  const exitCode = Number.isSafeInteger(data?.exit_code) ? Number(data.exit_code) : undefined;
  const codes: unknown = data?.pipeline_exit_codes;
  const pipelineCodes = tool === "bash" && Array.isArray(codes) && codes.length > 0 && codes.every(Number.isSafeInteger)
    ? codes as number[] : undefined;
  const kind = resultOutcome(data?.status, typeof data?.error === "string" && data.error.length > 0,
    exitCode, pipelineCodes?.some((code) => code !== 0) ?? false);
  return { kind, exitCode, pipelineCodes };
}

export function resultOutcome(status: unknown, error: boolean, code: unknown, pipelineNonzero: boolean) {
  if (typeof status === "string" && status.startsWith("rejected")) return "rejected";
  if (error || status === "failed" || (typeof status === "string" && status.startsWith("error"))
    || (typeof code === "number" && code !== 0)) return "error";
  if (!pipelineNonzero && (code === 0 || status === "ok" || status === "success" || status === "completed")) return "success";
  return "result";
}

type PendingCall = { step: number; id: string; name?: string };

function findCall(pending: PendingCall[], message: WireMessage) {
  const byId = message.function_call_id
    ? pending.filter((call) => call.id === message.function_call_id)
    : [];
  if (byId.length === 1) return byId[0];
  // Older providers may use different IDs in the call and its reply.
  // Only use a name when it identifies a single outstanding call.
  const byName = (byId.length ? byId : pending).filter((call) => call.name && call.name === message.name);
  return byName.length === 1 ? byName[0] : undefined;
}

export function observedTurns(messages: readonly WireMessage[]): ObservedTurn[] {
  const turns: ObservedTurn[] = [];
  let turn: ObservedTurn = { title: "", events: [], toAnswer: 0, toCall: 0 };
  let pending: PendingCall[] = [];
  for (const message of messages) {
    if (message.role === "user") {
      if (turn.events.length) turns.push(turn);
      const text = message.content.find((block) => block.type === "text")?.text;
      turn = { title: typeof text === "string" ? text.slice(0, 80) : "", events: [], toAnswer: 0, toCall: 0 };
      pending = [];
    }
    if (message.role === "function") {
      const output = message.content.flatMap((block) => {
        const value = block.type === "function" ? block.function : block.text;
        return typeof value === "string" ? [value] : [];
      }).join("\n");
      const call = findCall(pending, message);
      if (call) {
        turn.events[call.step - 1].linkedStep = turn.events.length + 1;
        pending.splice(pending.indexOf(call), 1);
      }
      const name = message.name ?? call?.name;
      turn.events.push({
        ...resultFields(output, name), name,
        detail: output, linkedStep: call?.step,
      });
    }
    if (message.role !== "assistant") continue;
    for (const block of message.content) {
      const afterThought = turn.events.at(-1)?.kind === "thinking";
      if (block.type === "thinking" && typeof block.thinking === "string" && block.thinking.trim()) {
        turn.events.push({ kind: "thinking", detail: block.thinking });
      } else if (block.type === "text" && typeof block.text === "string" && block.text.trim()) {
        turn.events.push({ kind: "answer", detail: block.text });
        if (afterThought) turn.toAnswer++;
      } else if (block.type === "function_call" || block.type === "thinking_function_call") {
        const call = block.function_call;
        if (!call || typeof call !== "object") continue;
        const { id, name, arguments: args } = call as Record<string, unknown>;
        const tool = typeof name === "string" ? name : undefined;
        turn.events.push({ kind: "call", name: tool, detail: typeof args === "string" ? args : JSON.stringify(args ?? {}) });
        pending.push({ step: turn.events.length, id: typeof id === "string" ? id : "", name: tool });
        if (afterThought) turn.toCall++;
      }
    }
  }
  if (turn.events.length) turns.push(turn);
  return turns;
}
