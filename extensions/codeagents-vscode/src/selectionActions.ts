/**
 * "Explain / Fix / Write tests" for an editor selection: the session mode
 * each action needs and the message it sends. Pure: no vscode.
 */
import type { ChatMode } from "./api";
import { fenceFor, fenceLanguage, lineRange } from "./format";

export type SelectionActionId = "explain" | "fix" | "tests";

export interface SelectionAction {
    id: SelectionActionId;
    command: string;
    /** Code action (lightbulb) title. */
    title: string;
    /** Sessions in this mode are offered; "New session…" creates one. */
    mode: ChatMode;
    instruction: string;
}

export const SELECTION_ACTIONS: Record<SelectionActionId, SelectionAction> = {
    explain: {
        id: "explain",
        command: "codeagents.explainSelection",
        title: "CodeAgents: Explain",
        mode: "ask",
        instruction:
            "Explain what the following code does: its purpose, how it works step by step, and anything " +
            "non-obvious such as edge cases, side effects or possible bugs. Read the surrounding code if you need more context.",
    },
    fix: {
        id: "fix",
        command: "codeagents.fixSelection",
        title: "CodeAgents: Fix",
        mode: "agent",
        instruction:
            "Find and fix the bug(s) in the following code. Read the surrounding code first, edit the file in place " +
            "with a minimal change, check the fix if you can (tests, a build or a quick run), then say what was wrong.",
    },
    tests: {
        id: "tests",
        command: "codeagents.writeTestsForSelection",
        title: "CodeAgents: Write tests",
        mode: "agent",
        instruction:
            "Write unit tests for the following code. Use the project's existing test framework and conventions, and " +
            "put the tests where the project keeps its tests. Cover normal cases, edge cases and error paths, then run " +
            "them. If a test fails because of a bug in the code, report the bug instead of weakening the test.",
    },
};

export const SELECTION_ACTION_IDS: readonly SelectionActionId[] = ["explain", "fix", "tests"];

// ── diagnostics ─────────────────────────────────────────────────────────

export type DiagnosticSeverityName = "error" | "warning" | "information" | "hint";

/** 0-based positions, like `vscode.Range`. */
export interface TextSpan {
    startLine: number;
    startCharacter: number;
    endLine: number;
    endCharacter: number;
}

export interface DiagnosticInfo extends TextSpan {
    severity: DiagnosticSeverityName;
    message: string;
    source?: string;
    code?: string | number;
}

/** At most this many diagnostics go into a message. */
export const MAX_DIAGNOSTICS = 20;

function cmp(aLine: number, aChar: number, bLine: number, bChar: number): number {
    return aLine - bLine || aChar - bChar;
}

/** True when `d` overlaps `span`; an empty `d` counts when it sits inside `span` (ends included). */
export function spansOverlap(d: TextSpan, span: TextSpan): boolean {
    const empty = cmp(d.startLine, d.startCharacter, d.endLine, d.endCharacter) === 0;
    if (empty) {
        return (
            cmp(d.startLine, d.startCharacter, span.startLine, span.startCharacter) >= 0 &&
            cmp(d.startLine, d.startCharacter, span.endLine, span.endCharacter) <= 0
        );
    }
    return (
        cmp(d.startLine, d.startCharacter, span.endLine, span.endCharacter) < 0 &&
        cmp(d.endLine, d.endCharacter, span.startLine, span.startCharacter) > 0
    );
}

/** Errors and warnings that overlap the span, errors first, then by position; capped. */
export function problemsInSpan(diags: readonly DiagnosticInfo[], span: TextSpan): DiagnosticInfo[] {
    const rank = (d: DiagnosticInfo): number => (d.severity === "error" ? 0 : 1);
    return diags
        .filter((d) => (d.severity === "error" || d.severity === "warning") && spansOverlap(d, span))
        .sort((a, b) => rank(a) - rank(b) || cmp(a.startLine, a.startCharacter, b.startLine, b.startCharacter))
        .slice(0, MAX_DIAGNOSTICS);
}

/** `- error at line 12:5 [ts 2322]: Type 'string' is not assignable…` (1-based). */
export function formatDiagnostic(d: DiagnosticInfo): string {
    const origin = [d.source, d.code === undefined || d.code === "" ? undefined : String(d.code)]
        .filter(Boolean)
        .join(" ");
    const message = d.message
        .trim()
        .split(/\r?\n/)
        .map((l, i) => (i === 0 ? l : `  ${l}`))
        .join("\n");
    return `- ${d.severity} at line ${d.startLine + 1}:${d.startCharacter + 1}${origin ? ` [${origin}]` : ""}: ${message}`;
}

// ── message ─────────────────────────────────────────────────────────────

export interface SelectionPromptInput {
    action: SelectionActionId;
    /** Project-relative path (or the URI for files outside it / untitled). */
    displayPath: string;
    /** 1-based, inclusive. */
    startLine: number;
    endLine: number;
    languageId: string;
    code: string;
    /** For "fix": problems VS Code reports in the selection (see problemsInSpan). */
    diagnostics?: readonly DiagnosticInfo[];
    /** The editor has unsaved changes, so the file on disk differs from `code`. */
    unsaved?: boolean;
}

/**
 * Message for the Explain / Fix / Write tests actions:
 *
 *     <instruction>
 *
 *     File: `src/a.ts`, lines 10-20 (typescript)
 *     ```typescript
 *     …
 *     ```
 *
 *     VS Code reports these problems in the selection:      (fix only)
 *     - error at line 12:5 [ts 2322]: …
 */
export function formatSelectionActionPrompt(input: SelectionPromptInput): string {
    const action = SELECTION_ACTIONS[input.action];
    const code = input.code.replace(/\s+$/, "");
    const fence = fenceFor(code);
    const lines = input.startLine === input.endLine ? "line" : "lines";
    const parts = [
        action.instruction,
        `File: \`${input.displayPath}\`, ${lines} ${lineRange(input.startLine, input.endLine)} (${input.languageId || "plaintext"})\n` +
            `${fence}${fenceLanguage(input.languageId)}\n${code}\n${fence}`,
    ];
    if (input.action === "fix") {
        const problems = input.diagnostics ?? [];
        parts.push(
            problems.length > 0
                ? `VS Code reports these problems in the selection:\n${problems.map(formatDiagnostic).join("\n")}`
                : "VS Code reports no errors or warnings in the selection."
        );
    }
    if (input.unsaved) {
        parts.push("Note: the file has unsaved changes in the editor; the code above is the editor's version.");
    }
    return parts.join("\n\n");
}
