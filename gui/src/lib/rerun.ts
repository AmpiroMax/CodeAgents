import { ApiError, BusyError } from "./sessionsApi";

/** User-facing text for a failed rerun. */
export function rerunErrorText(e: unknown): string {
  if (e instanceof BusyError) return "Чат ещё работает — дождитесь конца запуска или нажмите Stop.";
  if (e instanceof ApiError) {
    if (e.code === "message_not_found") return "Сообщение не найдено — чат изменился, откройте его заново.";
    if (e.status === 404 && (e.code === "not_found" || !e.code)) {
      return "Сервер не умеет повторно запускать сообщения — обновите CodeAgents.";
    }
    return e.message;
  }
  return e instanceof Error ? e.message : String(e);
}

/** ``true`` when the server has no rerun endpoint (an older backend):
 *  callers then fall back to sending the text as a new message. */
export function isMissingEndpoint(e: unknown): boolean {
  return e instanceof ApiError && e.status === 404 && (e.code === "not_found" || !e.code);
}
