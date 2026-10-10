/**
 * Accept / reject the agent's file edits from the diff cards
 * (``/chats/{id}/edits`` on the backend). Reject reverts the file only while
 * it still holds exactly the edited content; otherwise the server explains
 * why it can't (409) and nothing changes.
 */
import type { TimelineItem } from "./timeline";

export type EditStatus = "pending" | "accepted" | "rejected" | "unknown";

export type EditInfo = {
  id: string;
  status: EditStatus;
  path?: string;
};

export class EditDecisionError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code: string,
  ) {
    super(message);
  }
}

const enc = encodeURIComponent;

export async function fetchEditStatuses(
  base: string,
  chatId: string,
  ids: string[],
): Promise<Record<string, EditInfo>> {
  if (ids.length === 0) return {};
  const r = await fetch(`${base}/chats/${enc(chatId)}/edits?ids=${ids.map(enc).join(",")}`);
  if (!r.ok) throw new EditDecisionError(`HTTP ${r.status}`, r.status, "");
  const j = (await r.json()) as { edits?: Record<string, EditInfo> };
  return j.edits ?? {};
}

export async function decideEdit(
  base: string,
  chatId: string,
  editId: string,
  decision: "accept" | "reject",
): Promise<EditInfo> {
  const r = await fetch(`${base}/chats/${enc(chatId)}/edits/${enc(editId)}/${decision}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: "{}",
  });
  if (!r.ok) {
    let code = "";
    let message = `HTTP ${r.status}`;
    try {
      const j = (await r.json()) as { error?: string; message?: string };
      code = j.error ?? "";
      message = j.message || j.error || message;
    } catch {
      // not JSON
    }
    throw new EditDecisionError(message, r.status, code);
  }
  const j = (await r.json()) as { edit: EditInfo };
  return j.edit;
}

/** Ids of the edits shown as diff cards, in timeline order. */
export function editIdsOf(items: TimelineItem[]): string[] {
  const out: string[] = [];
  for (const item of items) {
    if (item.kind === "tool" && item.diff?.editId && !out.includes(item.diff.editId)) {
      out.push(item.diff.editId);
    }
  }
  return out;
}
