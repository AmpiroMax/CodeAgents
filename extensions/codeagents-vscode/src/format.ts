/**
 * Presentation helpers: status → icon mapping, tree descriptions and the text
 * of messages the extension sends on the user's behalf. Pure: no vscode.
 */
import { MODE_LABELS, type ChatMode, type ChatRecord, type ChatSummary, type SessionStatus } from "./api";

export interface StatusPresentation {
    /** Codicon id, e.g. `sync~spin`. */
    icon: string;
    /** Theme color id for the icon, if any. */
    color?: string;
    /** Short human label. */
    label: string;
}

/** Status icon for a session in the tree. Activity beats unread mail. */
export function statusPresentation(chat: Pick<ChatSummary, "status" | "inbox_unread">): StatusPresentation {
    switch (chat.status) {
        case "running":
            return { icon: "sync~spin", label: "Running" };
        case "awaiting_approval":
            return { icon: "bell-dot", color: "list.warningForeground", label: "Awaiting approval" };
        case "error":
            return { icon: "error", color: "list.errorForeground", label: "Error" };
        default:
            if (chat.inbox_unread > 0) {
                return {
                    icon: "mail",
                    color: "charts.blue",
                    label: `${chat.inbox_unread} unread message${chat.inbox_unread === 1 ? "" : "s"}`,
                };
            }
            return { icon: "comment-discussion", label: "Idle" };
    }
}

/** `contextValue` for tree items; menus match on the `session.<state>` prefix. */
export function sessionContextValue(status: SessionStatus): string {
    switch (status) {
        case "running":
            return "session.running";
        case "awaiting_approval":
            return "session.awaiting";
        case "error":
            return "session.error";
        default:
            return "session.idle";
    }
}

/** Tree description: `[✉ N · ]mode · last model`. */
export function sessionDescription(chat: Pick<ChatSummary, "mode" | "last_model" | "inbox_unread">): string {
    const parts: string[] = [];
    if (chat.inbox_unread > 0) {
        parts.push(`✉ ${chat.inbox_unread}`);
    }
    parts.push(MODE_LABELS[chat.mode]);
    if (chat.last_model) {
        parts.push(chat.last_model);
    }
    return parts.join(" · ");
}

export const MODE_DESCRIPTIONS: Record<ChatMode, string> = {
    agent: "Edits files and runs tools",
    plan: "Explores and writes a plan before building",
    ask: "Answers questions, read-only",
};

/** "just now", "5 min ago", "3 h ago", "2 d ago", or a date. */
export function formatRelativeTime(iso: string, now: number = Date.now()): string {
    const t = Date.parse(iso);
    if (!Number.isFinite(t)) {
        return "";
    }
    const s = Math.round((now - t) / 1000);
    if (s < 45) {
        return "just now";
    }
    const m = Math.round(s / 60);
    if (m < 60) {
        return `${m} min ago`;
    }
    const h = Math.round(m / 60);
    if (h < 24) {
        return `${h} h ago`;
    }
    const d = Math.round(h / 24);
    if (d < 30) {
        return `${d} d ago`;
    }
    return new Date(t).toISOString().slice(0, 10);
}

/** Newest first, by `updated_at` (unparseable dates last), stable otherwise. */
export function sortChats<T extends Pick<ChatSummary, "updated_at">>(chats: readonly T[]): T[] {
    const key = (c: T): number => {
        const t = Date.parse(c.updated_at);
        return Number.isFinite(t) ? t : -Infinity;
    };
    return chats
        .map((c) => ({ c, k: key(c) }))
        .sort((a, b) => b.k - a.k)
        .map((x) => x.c);
}

export interface SessionCounts {
    running: number;
    awaiting: number;
    error: number;
    unread: number;
}

export function countSessions(
    statuses: Iterable<SessionStatus>,
    unread: Iterable<number> = []
): SessionCounts {
    const counts: SessionCounts = { running: 0, awaiting: 0, error: 0, unread: 0 };
    for (const s of statuses) {
        if (s === "running") {
            counts.running++;
        } else if (s === "awaiting_approval") {
            counts.awaiting++;
        } else if (s === "error") {
            counts.error++;
        }
    }
    for (const n of unread) {
        counts.unread += n;
    }
    return counts;
}

// ── outgoing message text ───────────────────────────────────────────────

/** A backtick fence longer than any backtick run inside `code`. */
export function fenceFor(code: string): string {
    let longest = 0;
    for (const m of code.matchAll(/`+/g)) {
        longest = Math.max(longest, m[0].length);
    }
    return "`".repeat(Math.max(3, longest + 1));
}

const FENCE_LANG_ALIASES: Record<string, string> = {
    plaintext: "",
    typescriptreact: "tsx",
    javascriptreact: "jsx",
    shellscript: "bash",
    "jsonc": "json",
};

export function fenceLanguage(languageId: string | undefined): string {
    if (!languageId) {
        return "";
    }
    return FENCE_LANG_ALIASES[languageId] ?? languageId;
}

export function fencedCode(code: string, languageId?: string): string {
    const trimmed = code.replace(/\s+$/, "");
    const fence = fenceFor(trimmed);
    return `${fence}${fenceLanguage(languageId)}\n${trimmed}\n${fence}`;
}

function appendNote(text: string, note?: string): string {
    const trimmed = note?.trim();
    return trimmed ? `${text}\n\n${trimmed}` : text;
}

export function lineRange(startLine: number, endLine: number): string {
    return startLine === endLine ? `${startLine}` : `${startLine}-${endLine}`;
}

/**
 * 1-based, inclusive lines of a selection given 0-based positions. A
 * selection ending at column 0 of a later line covers whole lines only.
 */
export function selectionLineRange(
    start: { line: number },
    end: { line: number; character: number }
): { startLine: number; endLine: number } {
    return {
        startLine: start.line + 1,
        endLine: end.character === 0 && end.line > start.line ? end.line : end.line + 1,
    };
}

/**
 * Message for "Send Selection to Session":
 *
 *     From src/a.ts:10-20:
 *     ```ts
 *     …
 *     ```
 *
 *     <note>
 */
export function formatSelectionMessage(opts: {
    displayPath: string;
    startLine: number;
    endLine: number;
    languageId?: string;
    code: string;
    note?: string;
}): string {
    const header = `From ${opts.displayPath}:${lineRange(opts.startLine, opts.endLine)}:`;
    return appendNote(`${header}\n${fencedCode(opts.code, opts.languageId)}`, opts.note);
}

/** Message for "Ask About This File". */
export function formatFileQuestion(displayPath: string, question: string): string {
    return `About the file \`${displayPath}\`:\n\n${question.trim()}`;
}

/** Message for "Send Message to Session…" when forwarding another session's text. */
export function formatForwardedMessage(opts: {
    fromTitle: string;
    fromChatId: string;
    text: string;
    note?: string;
}): string {
    const text = `[Forwarded by the user from session «${opts.fromTitle}» (${opts.fromChatId})]\n\n${opts.text.trim()}`;
    return appendNote(text, opts.note);
}

/** Text of the last assistant message that has any text content. */
export function lastAssistantText(chat: Pick<ChatRecord, "messages">): string | undefined {
    for (let i = chat.messages.length - 1; i >= 0; i--) {
        const m = chat.messages[i];
        if (!m || m.role !== "assistant") {
            continue;
        }
        const text = m.content
            .filter((c) => c.type === "text" && typeof c.text === "string")
            .map((c) => c.text as string)
            .join("\n")
            .trim();
        if (text) {
            return text;
        }
    }
    return undefined;
}

/** Truncate for previews in pickers/notifications. */
export function truncate(text: string, max: number): string {
    const flat = text.replace(/\s+/g, " ").trim();
    return flat.length <= max ? flat : flat.slice(0, Math.max(0, max - 1)) + "…";
}
