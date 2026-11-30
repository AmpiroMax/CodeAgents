/**
 * Command handlers. Every handler accepts the tree node it was invoked on
 * (context menus), a chat id (programmatic), or nothing (palette → picker).
 */
import * as path from "path";
import * as vscode from "vscode";
import { ApiError, CHAT_MODES, MODE_LABELS, ChatMode, ChatSummary, CodeAgentsClient } from "./api";
import { BackendManager, BackendMonitor, Settings } from "./backend";
import { SessionPanelState } from "./embed";
import {
    formatFileQuestion,
    formatForwardedMessage,
    formatRelativeTime,
    formatSelectionMessage,
    lastAssistantText,
    MODE_DESCRIPTIONS,
    selectionLineRange,
    sessionDescription,
    statusPresentation,
    truncate,
} from "./format";
import { toggleCompletions } from "./inline";
import { ChatRef, ProjectGroup, SessionsModel } from "./model";
import { GuiOpenFileMessage, SessionPanelManager } from "./panels";
import { displayPath, resolveOpenFileRequest } from "./paths";
import {
    DiagnosticInfo,
    DiagnosticSeverityName,
    formatSelectionActionPrompt,
    problemsInSpan,
    SELECTION_ACTIONS,
    SelectionActionId,
} from "./selectionActions";
import { isGroupNode, isSessionNode } from "./tree";

export interface Services {
    client: CodeAgentsClient;
    model: SessionsModel;
    panels: SessionPanelManager;
    backend: BackendManager;
    monitor: BackendMonitor;
    log: vscode.LogOutputChannel;
    settings(): Settings;
}

const MODE_ICONS: Record<ChatMode, string> = {
    agent: "tools",
    plan: "checklist",
    ask: "question",
};

export function registerCommands(context: vscode.ExtensionContext, s: Services): void {
    const register = (id: string, fn: (...args: unknown[]) => Promise<unknown> | unknown): void => {
        context.subscriptions.push(
            vscode.commands.registerCommand(id, async (...args: unknown[]) => {
                try {
                    return await fn(...args);
                } catch (err) {
                    reportError(s, err);
                    return undefined;
                }
            })
        );
    };

    register("codeagents.newSession", (arg) => newSession(s, arg));
    register("codeagents.openSession", (arg) => openSession(s, arg, vscode.ViewColumn.Active));
    register("codeagents.openSessionToSide", (arg) => openSession(s, arg, vscode.ViewColumn.Beside));
    register("codeagents.openSessionInNewWindow", (arg) => openSessionInNewWindow(s, arg));
    register("codeagents.renameSession", (arg) => renameSession(s, arg));
    register("codeagents.deleteSession", (arg) => deleteSession(s, arg));
    register("codeagents.cancelRun", (arg) => cancelRun(s, arg));
    register("codeagents.refresh", () => refresh(s));
    register("codeagents.sendSelection", () => sendSelection(s));
    register("codeagents.insertSelection", () => insertSelection(s));
    register(SELECTION_ACTIONS.explain.command, (...args) => selectionAction(s, "explain", args));
    register(SELECTION_ACTIONS.fix.command, (...args) => selectionAction(s, "fix", args));
    register(SELECTION_ACTIONS.tests.command, (...args) => selectionAction(s, "tests", args));
    register("codeagents.toggleCompletions", () => toggleCompletions());
    register("codeagents.askAboutFile", (arg) => askAboutFile(s, arg));
    register("codeagents.forwardMessage", (arg) => forwardMessage(s, arg));
    register("codeagents.startBackend", async () => {
        if (await s.backend.start()) {
            await s.model.refreshAll();
        }
    });
    register("codeagents.stopBackend", () => s.backend.stop());
    register("codeagents.configureBackend", () => s.backend.configure());
    register("codeagents.showBackendLog", () => s.backend.showLog());
    register("codeagents.openInApp", () => vscode.env.openExternal(vscode.Uri.parse(`${serverBase(s)}/ui/`)));
    register("codeagents.showStatusMenu", () => showStatusMenu(s));
}

// ── helpers ─────────────────────────────────────────────────────────────

function serverBase(s: Services): string {
    return s.settings().serverUrl.replace(/\/+$/, "");
}

function reportError(s: Services, err: unknown): void {
    const msg = err instanceof Error ? err.message : String(err);
    s.log.error(msg);
    if (err instanceof ApiError && err.isNetwork) {
        void s.monitor.check();
        void vscode.window.showErrorMessage(`CodeAgents: ${msg}`, "Start Backend").then((pick) => {
            if (pick) {
                void vscode.commands.executeCommand("codeagents.startBackend");
            }
        });
        return;
    }
    void vscode.window.showErrorMessage(`CodeAgents: ${msg}`);
}

async function ensureBackend(s: Services): Promise<boolean> {
    if (s.monitor.up || (await s.monitor.check())) {
        if (!s.model.loaded) {
            await s.model.refreshAll();
        }
        return true;
    }
    const pick = await vscode.window.showErrorMessage(
        `CodeAgents backend is not reachable at ${serverBase(s)}.`,
        "Start Backend",
        "Configure Backend…"
    );
    if (pick === "Start Backend") {
        if (await s.backend.start()) {
            await s.model.refreshAll();
            return true;
        }
    } else if (pick === "Configure Backend…") {
        await s.backend.configure();
    }
    return false;
}

function chatFromArg(s: Services, arg: unknown): ChatRef | undefined {
    if (isSessionNode(arg)) {
        return s.model.findChat(arg.chat.id) ?? { chat: arg.chat, group: arg.group };
    }
    if (typeof arg === "string") {
        return s.model.findChat(arg);
    }
    return undefined;
}

function groupLabel(g: ProjectGroup): string {
    return g.folder?.name ?? g.project.name;
}

type SessionItem = vscode.QuickPickItem & { ref?: ChatRef; isNew?: boolean };

interface PickSessionOptions {
    title: string;
    placeHolder?: string;
    /** Put this chat first (e.g. the last focused panel). */
    preferChatId?: string;
    /** Then the chats of the project containing this file. */
    preferUri?: vscode.Uri;
    excludeChatId?: string;
    filter?: (chat: ChatSummary) => boolean;
    allowNew?: boolean;
    /** Label of the "New session…" item. */
    newLabel?: string;
    /** pickTarget: create the new session in this mode right away (no mode/title prompts). */
    newMode?: ChatMode;
}

async function pickSession(s: Services, opts: PickSessionOptions): Promise<ChatRef | "new" | undefined> {
    if (!s.model.loaded) {
        await s.model.refreshAll();
    }
    const preferGroup = opts.preferUri ? s.model.groupForUri(opts.preferUri) : undefined;
    const refs = s.model
        .allChats()
        .filter((r) => r.chat.id !== opts.excludeChatId && (!opts.filter || opts.filter(r.chat)));
    const rank = (r: ChatRef): number =>
        r.chat.id === opts.preferChatId ? 0 : preferGroup && r.group === preferGroup ? 1 : 2;
    const ordered = refs
        .map((r, i) => ({ r, i }))
        .sort((a, b) => rank(a.r) - rank(b.r) || a.i - b.i)
        .map((x) => x.r);
    const multi = s.model.projectGroups.length > 1;
    const items: SessionItem[] = ordered.map((ref) => {
        const p = statusPresentation(ref.chat);
        const when = formatRelativeTime(ref.chat.updated_at);
        const detailParts = [multi ? groupLabel(ref.group) : "", p.label, when].filter(Boolean);
        return {
            label: `$(${p.icon}) ${ref.chat.title}`,
            description:
                (ref.chat.id === opts.preferChatId ? "last used · " : "") + sessionDescription(ref.chat),
            detail: detailParts.join(" · "),
            ref,
        };
    });
    if (opts.allowNew) {
        items.push({ label: `$(add) ${opts.newLabel ?? "New session…"}`, alwaysShow: true, isNew: true });
    }
    if (items.length === 0) {
        void vscode.window.showInformationMessage("CodeAgents: no matching sessions.");
        return undefined;
    }
    if (items.length === 1 && items[0]?.isNew) {
        return "new";
    }
    const pick = await vscode.window.showQuickPick(items, {
        title: opts.title,
        placeHolder: opts.placeHolder ?? "Select a session",
        matchOnDescription: true,
        matchOnDetail: true,
    });
    if (!pick) {
        return undefined;
    }
    return pick.isNew ? "new" : pick.ref;
}

/**
 * pickSession + "New session…" handled: with `newMode` the session is created
 * in that mode (opened later by `deliver`), otherwise via New Session (asks
 * mode and title, opens it).
 */
async function pickTarget(s: Services, opts: PickSessionOptions): Promise<ChatRef | undefined> {
    const picked = await pickSession(s, { ...opts, allowNew: true });
    if (picked === "new") {
        const preferGroup = opts.preferUri ? s.model.groupForUri(opts.preferUri) : undefined;
        if (opts.newMode) {
            const group = preferGroup?.project.id ? preferGroup : await pickProject(s, opts.preferUri);
            return group ? createSession(s, group, opts.newMode) : undefined;
        }
        const created = await newSession(s, preferGroup);
        return created ? s.model.findChat(created.id) : undefined;
    }
    return picked;
}

async function createSession(s: Services, group: ProjectGroup, mode: ChatMode, title = ""): Promise<ChatRef> {
    const chat = await s.client.createChat(group.project.id, { mode, ...(title ? { title } : {}) });
    s.model.upsertChat(chat);
    return s.model.findChat(chat.id) ?? { chat, group };
}

async function pickProject(s: Services, preferUri?: vscode.Uri): Promise<ProjectGroup | undefined> {
    const groups = s.model.projectGroups.filter((g) => g.project.id);
    if (groups.length === 0) {
        void vscode.window.showErrorMessage(
            s.model.lastError
                ? `CodeAgents: no project available (${s.model.lastError}).`
                : "CodeAgents: no project available for this workspace."
        );
        return undefined;
    }
    if (groups.length === 1) {
        return groups[0];
    }
    const preferred = preferUri ? s.model.groupForUri(preferUri) : undefined;
    const ordered = preferred ? [preferred, ...groups.filter((g) => g !== preferred)] : groups;
    const pick = await vscode.window.showQuickPick(
        ordered.map((g) => ({ label: `$(root-folder) ${groupLabel(g)}`, description: g.project.root, group: g })),
        { title: "Project for the new session" }
    );
    return pick?.group;
}

async function pickMode(title: string): Promise<ChatMode | undefined> {
    const pick = await vscode.window.showQuickPick(
        CHAT_MODES.map((mode) => ({
            label: `$(${MODE_ICONS[mode]}) ${MODE_LABELS[mode]}`,
            description: MODE_DESCRIPTIONS[mode],
            mode,
        })),
        { title, placeHolder: "Mode" }
    );
    return pick?.mode;
}

/**
 * Send a user message to a session (starts a run). Handles 409 busy by
 * offering to put the text into the session's composer instead.
 */
async function deliver(s: Services, ref: ChatRef, text: string, opts: { focus: boolean }): Promise<boolean> {
    const openPanel = (): Promise<vscode.WebviewPanel> =>
        s.panels.open(ref.chat, {
            column: s.panels.has(ref.chat.id) ? undefined : vscode.ViewColumn.Beside,
        });
    try {
        await s.client.sendMessage(ref.chat.id, { text });
    } catch (err) {
        if (err instanceof ApiError && err.isBusy) {
            const pick = await vscode.window.showWarningMessage(
                `«${ref.chat.title}» is busy with another run. Put the text into its composer instead?`,
                "Add to Composer",
                "Open Session"
            );
            if (pick === "Add to Composer") {
                await openPanel();
                s.panels.insertText(ref.chat.id, text);
            } else if (pick === "Open Session") {
                await openPanel();
            }
            return false;
        }
        throw err;
    }
    s.model.setStatus(ref.chat.id, "running");
    if (opts.focus) {
        await openPanel();
    } else {
        void vscode.window
            .showInformationMessage(`CodeAgents: message sent to «${ref.chat.title}».`, "Open Session")
            .then((pick) => (pick ? openPanel() : undefined));
    }
    return true;
}

/** Project-relative path of a document, or its URI when it is not a file. */
function documentLabel(doc: vscode.TextDocument, root: string | undefined): string {
    return doc.uri.scheme === "file" ? displayPath(doc.uri.fsPath, root) : doc.uri.toString(true);
}

function selectionText(
    doc: vscode.TextDocument,
    sel: vscode.Range,
    root: string | undefined,
    note?: string
): string {
    return formatSelectionMessage({
        displayPath: documentLabel(doc, root),
        ...selectionLineRange(sel.start, sel.end),
        languageId: doc.languageId,
        code: doc.getText(sel),
        ...(note !== undefined ? { note } : {}),
    });
}

const SEVERITY_NAMES: Record<vscode.DiagnosticSeverity, DiagnosticSeverityName> = {
    [vscode.DiagnosticSeverity.Error]: "error",
    [vscode.DiagnosticSeverity.Warning]: "warning",
    [vscode.DiagnosticSeverity.Information]: "information",
    [vscode.DiagnosticSeverity.Hint]: "hint",
};

function diagnosticInfo(d: vscode.Diagnostic): DiagnosticInfo {
    const code = typeof d.code === "object" ? d.code.value : d.code;
    return {
        severity: SEVERITY_NAMES[d.severity],
        message: d.message,
        startLine: d.range.start.line,
        startCharacter: d.range.start.character,
        endLine: d.range.end.line,
        endCharacter: d.range.end.character,
        ...(d.source ? { source: d.source } : {}),
        ...(code !== undefined ? { code } : {}),
    };
}

/**
 * The selection a selection action works on: `(uri, range)` from a code
 * action, otherwise the active editor's selection (context menu, palette).
 */
async function actionSelection(args: unknown[]): Promise<{ doc: vscode.TextDocument; range: vscode.Range } | undefined> {
    const [uri, range] = args;
    if (uri instanceof vscode.Uri && range instanceof vscode.Range && !range.isEmpty) {
        const doc =
            vscode.workspace.textDocuments.find((d) => d.uri.toString() === uri.toString()) ??
            (await vscode.workspace.openTextDocument(uri));
        return { doc, range };
    }
    const editor = vscode.window.activeTextEditor;
    if (!editor || editor.selection.isEmpty) {
        return undefined;
    }
    return { doc: editor.document, range: editor.selection };
}

// ── commands ────────────────────────────────────────────────────────────

export async function newSession(s: Services, arg?: unknown): Promise<ChatSummary | undefined> {
    if (!(await ensureBackend(s))) {
        return undefined;
    }
    let group: ProjectGroup | undefined;
    if (isGroupNode(arg) && arg.group.project.id) {
        group = arg.group;
    } else if (arg && typeof arg === "object" && "project" in arg && "chats" in arg) {
        group = arg as ProjectGroup;
    }
    group ??= await pickProject(s, vscode.window.activeTextEditor?.document.uri);
    if (!group) {
        return undefined;
    }
    const mode = await pickMode(`New session in ${groupLabel(group)}`);
    if (!mode) {
        return undefined;
    }
    const title = await vscode.window.showInputBox({
        title: `New ${mode} session in ${groupLabel(group)}`,
        prompt: "Session title (optional)",
        placeHolder: "Leave empty to name it from the first message",
    });
    if (title === undefined) {
        return undefined;
    }
    const { chat } = await createSession(s, group, mode, title.trim());
    await s.panels.open(chat, { column: vscode.ViewColumn.Active });
    return chat;
}

async function resolveChat(s: Services, arg: unknown, title: string, filter?: (c: ChatSummary) => boolean): Promise<ChatRef | undefined> {
    const fromArg = chatFromArg(s, arg);
    if (fromArg) {
        return fromArg;
    }
    if (!(await ensureBackend(s))) {
        return undefined;
    }
    const picked = await pickSession(s, {
        title,
        ...(s.panels.lastActiveChatId ? { preferChatId: s.panels.lastActiveChatId } : {}),
        ...(vscode.window.activeTextEditor ? { preferUri: vscode.window.activeTextEditor.document.uri } : {}),
        ...(filter ? { filter } : {}),
    });
    return picked === "new" ? undefined : picked;
}

async function openSession(s: Services, arg: unknown, column: vscode.ViewColumn): Promise<void> {
    let ref = chatFromArg(s, arg);
    if (!ref) {
        if (!(await ensureBackend(s))) {
            return;
        }
        const picked = await pickSession(s, {
            title: "Open CodeAgents session",
            allowNew: true,
            ...(vscode.window.activeTextEditor ? { preferUri: vscode.window.activeTextEditor.document.uri } : {}),
        });
        if (picked === "new") {
            await newSession(s);
            return;
        }
        ref = picked;
    }
    if (ref) {
        await s.panels.open(ref.chat, { column, moveIfOpen: column === vscode.ViewColumn.Beside });
    }
}

async function openSessionInNewWindow(s: Services, arg: unknown): Promise<void> {
    const ref = await resolveChat(s, arg, "Open session in a new window");
    if (!ref) {
        return;
    }
    const panel = await s.panels.open(ref.chat, { column: vscode.ViewColumn.Active });
    panel.reveal(undefined, false);
    try {
        await vscode.commands.executeCommand("workbench.action.moveEditorToNewWindow");
    } catch {
        void vscode.window.showInformationMessage(
            "CodeAgents: this editor cannot move editors into a new window (needs VS Code 1.85+). Drag the tab out or use “Open to the Side”."
        );
    }
}

async function renameSession(s: Services, arg: unknown): Promise<void> {
    const ref = await resolveChat(s, arg, "Rename session");
    if (!ref) {
        return;
    }
    const title = await vscode.window.showInputBox({
        title: "Rename session",
        value: ref.chat.title,
        validateInput: (v) => (v.trim() ? undefined : "The title cannot be empty"),
    });
    if (!title || title.trim() === ref.chat.title) {
        return;
    }
    await s.client.renameChat(ref.chat.id, title.trim());
    s.model.setTitle(ref.chat.id, title.trim());
}

async function deleteSession(s: Services, arg: unknown): Promise<void> {
    const ref = await resolveChat(s, arg, "Delete session");
    if (!ref) {
        return;
    }
    const running = ref.chat.status === "running" || ref.chat.status === "awaiting_approval";
    const choice = await vscode.window.showWarningMessage(
        `Delete session «${ref.chat.title}»?`,
        {
            modal: true,
            detail:
                "Its whole history is deleted on the server and cannot be restored." +
                (running ? " The session is running right now." : ""),
        },
        "Delete"
    );
    if (choice !== "Delete") {
        return;
    }
    if (running) {
        try {
            await s.client.cancelRun(ref.chat.id);
        } catch {
            /* best effort */
        }
    }
    await s.client.deleteChat(ref.chat.id);
    s.panels.close(ref.chat.id);
    s.model.removeChat(ref.chat.id);
    s.model.scheduleProjectRefresh(ref.group.project.id);
}

async function cancelRun(s: Services, arg: unknown): Promise<void> {
    const ref = await resolveChat(
        s,
        arg,
        "Stop the run of which session?",
        (c) => c.status === "running" || c.status === "awaiting_approval"
    );
    if (!ref) {
        return;
    }
    const cancelled = await s.client.cancelRun(ref.chat.id);
    vscode.window.setStatusBarMessage(
        cancelled ? `CodeAgents: stopping «${ref.chat.title}»` : `CodeAgents: «${ref.chat.title}» had no active run`,
        4000
    );
}

async function refresh(s: Services): Promise<void> {
    if (await s.monitor.check()) {
        await s.model.refreshAll();
    } else {
        s.model.markUnavailable(s.monitor.lastError ?? "backend not reachable");
    }
}

async function sendSelection(s: Services): Promise<void> {
    const editor = vscode.window.activeTextEditor;
    if (!editor || editor.selection.isEmpty) {
        void vscode.window.showWarningMessage("CodeAgents: select some code first.");
        return;
    }
    if (!(await ensureBackend(s))) {
        return;
    }
    const { document: doc, selection } = editor;
    const ref = await pickTarget(s, {
        title: "Send selection to session",
        preferUri: doc.uri,
        ...(s.panels.lastActiveChatId ? { preferChatId: s.panels.lastActiveChatId } : {}),
    });
    if (!ref) {
        return;
    }
    const note = await vscode.window.showInputBox({
        title: `Send to «${ref.chat.title}»`,
        prompt: "Add a question or instruction (optional) — Enter sends, Esc cancels",
        placeHolder: "e.g. Why does this fail on empty input?",
    });
    if (note === undefined) {
        return;
    }
    await deliver(s, ref, selectionText(doc, selection, ref.group.project.root, note), { focus: true });
}

async function insertSelection(s: Services): Promise<void> {
    const editor = vscode.window.activeTextEditor;
    if (!editor || editor.selection.isEmpty) {
        void vscode.window.showWarningMessage("CodeAgents: select some code first.");
        return;
    }
    if (!(await ensureBackend(s))) {
        return;
    }
    const { document: doc, selection } = editor;
    const ref = await pickTarget(s, {
        title: "Add selection to the composer of…",
        preferUri: doc.uri,
        ...(s.panels.lastActiveChatId ? { preferChatId: s.panels.lastActiveChatId } : {}),
    });
    if (!ref) {
        return;
    }
    const text = selectionText(doc, selection, ref.group.project.root);
    await s.panels.open(ref.chat, {
        column: s.panels.has(ref.chat.id) ? undefined : vscode.ViewColumn.Beside,
    });
    s.panels.insertText(ref.chat.id, text + "\n\n");
}

/**
 * Explain (ask session) / Fix / Write tests (agent session): send the
 * selection with an instruction; Fix adds the diagnostics in the selection.
 */
async function selectionAction(s: Services, id: SelectionActionId, args: unknown[]): Promise<void> {
    const target = await actionSelection(args);
    if (!target) {
        void vscode.window.showWarningMessage("CodeAgents: select some code first.");
        return;
    }
    if (!(await ensureBackend(s))) {
        return;
    }
    const action = SELECTION_ACTIONS[id];
    const { doc, range } = target;
    const ref = await pickTarget(s, {
        title: `${action.title} — send to which ${MODE_LABELS[action.mode]} session?`,
        preferUri: doc.uri,
        ...(s.panels.lastActiveChatId ? { preferChatId: s.panels.lastActiveChatId } : {}),
        filter: (c) => c.mode === action.mode,
        newLabel: `New ${MODE_LABELS[action.mode]} session…`,
        newMode: action.mode,
    });
    if (!ref) {
        return;
    }
    const diagnostics =
        id === "fix"
            ? problemsInSpan(vscode.languages.getDiagnostics(doc.uri).map(diagnosticInfo), {
                  startLine: range.start.line,
                  startCharacter: range.start.character,
                  endLine: range.end.line,
                  endCharacter: range.end.character,
              })
            : undefined;
    const text = formatSelectionActionPrompt({
        action: id,
        displayPath: documentLabel(doc, ref.group.project.root),
        ...selectionLineRange(range.start, range.end),
        languageId: doc.languageId,
        code: doc.getText(range),
        ...(diagnostics ? { diagnostics } : {}),
        unsaved: doc.isDirty && doc.uri.scheme === "file",
    });
    await deliver(s, ref, text, { focus: true });
}

async function askAboutFile(s: Services, arg: unknown): Promise<void> {
    const uri = arg instanceof vscode.Uri ? arg : vscode.window.activeTextEditor?.document.uri;
    if (!uri || uri.scheme !== "file") {
        void vscode.window.showWarningMessage("CodeAgents: open or select a file first.");
        return;
    }
    if (!(await ensureBackend(s))) {
        return;
    }
    const ref = await pickTarget(s, {
        title: `Ask about ${path.basename(uri.fsPath)}`,
        preferUri: uri,
        ...(s.panels.lastActiveChatId ? { preferChatId: s.panels.lastActiveChatId } : {}),
    });
    if (!ref) {
        return;
    }
    const where = displayPath(uri.fsPath, ref.group.project.root);
    const question = await vscode.window.showInputBox({
        title: `Ask «${ref.chat.title}» about ${where}`,
        prompt: "Your question",
        validateInput: (v) => (v.trim() ? undefined : "Type a question"),
    });
    if (!question?.trim()) {
        return;
    }
    await deliver(s, ref, formatFileQuestion(where, question), { focus: true });
}

async function forwardMessage(s: Services, arg: unknown): Promise<void> {
    if (!(await ensureBackend(s))) {
        return;
    }
    let target = chatFromArg(s, arg);
    if (!target) {
        const picked = await pickSession(s, {
            title: "Send a message to which session?",
            ...(s.panels.lastActiveChatId ? { preferChatId: s.panels.lastActiveChatId } : {}),
        });
        target = picked === "new" ? undefined : picked;
    }
    if (!target) {
        return;
    }
    const to = target;
    const clip = (await vscode.env.clipboard.readText()).trim();
    type What = vscode.QuickPickItem & { id: "type" | "forward" | "clipboard" };
    const choices: What[] = [
        { id: "type", label: "$(edit) Type a message…" },
        { id: "forward", label: "$(reply) Forward the last reply of another session…" },
    ];
    if (clip) {
        choices.push({ id: "clipboard", label: "$(clippy) Send the clipboard contents", description: truncate(clip, 60) });
    }
    const what = await vscode.window.showQuickPick(choices, { title: `Message to «${to.chat.title}»` });
    if (!what) {
        return;
    }
    let text: string | undefined;
    switch (what.id) {
        case "type":
            text = await vscode.window.showInputBox({
                title: `Message to «${to.chat.title}»`,
                prompt: "Delivered as a user message and starts a run",
                validateInput: (v) => (v.trim() ? undefined : "Type a message"),
            });
            break;
        case "clipboard":
            text = clip;
            break;
        case "forward": {
            const source = await pickSession(s, {
                title: `Forward to «${to.chat.title}» from which session?`,
                excludeChatId: to.chat.id,
            });
            if (!source || source === "new") {
                return;
            }
            const record = await s.client.getChat(source.chat.id);
            const last = lastAssistantText(record);
            if (!last) {
                void vscode.window.showInformationMessage(`CodeAgents: «${source.chat.title}» has no reply to forward yet.`);
                return;
            }
            const note = await vscode.window.showInputBox({
                title: `Forward «${source.chat.title}» → «${to.chat.title}»`,
                prompt: `Add a note (optional). Forwarding: ${truncate(last, 80)}`,
            });
            if (note === undefined) {
                return;
            }
            text = formatForwardedMessage({ fromTitle: source.chat.title, fromChatId: source.chat.id, text: last, note });
            break;
        }
    }
    if (!text?.trim()) {
        return;
    }
    await deliver(s, to, text, { focus: false });
}

async function showStatusMenu(s: Services): Promise<void> {
    type Action = vscode.QuickPickItem & { run?: () => unknown };
    const up = s.monitor.up || (await s.monitor.check());
    const items: Action[] = [];
    const sep = (label: string): Action => ({ label, kind: vscode.QuickPickItemKind.Separator });
    if (up) {
        const counts = s.model.counts();
        items.push(
            sep(`Backend running · ${counts.running} running · ${counts.awaiting} awaiting approval`),
            { label: "$(add) New Session…", run: () => vscode.commands.executeCommand("codeagents.newSession") },
            { label: "$(comment-discussion) Open Session…", run: () => vscode.commands.executeCommand("codeagents.openSession") },
            { label: "$(mail) Send Message to Session…", run: () => vscode.commands.executeCommand("codeagents.forwardMessage") },
            { label: "$(refresh) Refresh Sessions", run: () => vscode.commands.executeCommand("codeagents.refresh") },
            { label: "$(link-external) Open CodeAgents in Browser", run: () => vscode.commands.executeCommand("codeagents.openInApp") }
        );
    } else {
        items.push(
            sep(`Backend not reachable at ${serverBase(s)}`),
            { label: "$(play) Start Backend", run: () => vscode.commands.executeCommand("codeagents.startBackend") },
            { label: "$(refresh) Retry Connection", run: () => vscode.commands.executeCommand("codeagents.refresh") }
        );
    }
    items.push(sep("Backend"));
    if (s.backend.ownedPid() !== undefined) {
        items.push({ label: "$(debug-stop) Stop Backend", run: () => vscode.commands.executeCommand("codeagents.stopBackend") });
    }
    items.push(
        { label: "$(output) Show Backend Log", run: () => vscode.commands.executeCommand("codeagents.showBackendLog") },
        { label: "$(gear) Configure Backend…", run: () => vscode.commands.executeCommand("codeagents.configureBackend") },
        {
            label: "$(settings-gear) Open Settings",
            run: () => vscode.commands.executeCommand("workbench.action.openSettings", "codeagents"),
        }
    );
    const pick = await vscode.window.showQuickPick(items, { title: "CodeAgents" });
    await pick?.run?.();
}

// ── GUI → editor ────────────────────────────────────────────────────────

/** Column for files opened from a session panel: never on top of the panel itself. */
function editorColumnFor(panel: vscode.WebviewPanel): vscode.ViewColumn {
    const panelColumn = panel.viewColumn;
    const other = vscode.window.visibleTextEditors.find((e) => e.viewColumn !== undefined && e.viewColumn !== panelColumn);
    if (other?.viewColumn !== undefined) {
        return other.viewColumn;
    }
    return panelColumn === vscode.ViewColumn.One ? vscode.ViewColumn.Beside : vscode.ViewColumn.One;
}

export async function openFileFromGui(
    s: Services,
    msg: GuiOpenFileMessage,
    state: SessionPanelState,
    panel: vscode.WebviewPanel
): Promise<void> {
    const root =
        (await s.model.projectRoot(state.projectId)) ??
        vscode.workspace.workspaceFolders?.find((f) => f.uri.scheme === "file")?.uri.fsPath;
    const loc = resolveOpenFileRequest(msg, root);
    if (!loc) {
        void vscode.window.showWarningMessage(`CodeAgents: cannot resolve path ${JSON.stringify(msg.path)}.`);
        return;
    }
    const uri = vscode.Uri.file(loc.path);
    let stat: vscode.FileStat;
    try {
        stat = await vscode.workspace.fs.stat(uri);
    } catch {
        void vscode.window.showWarningMessage(`CodeAgents: file not found: ${loc.path}`);
        return;
    }
    if (stat.type & vscode.FileType.Directory) {
        await vscode.commands.executeCommand("revealInExplorer", uri);
        return;
    }
    const doc = await vscode.workspace.openTextDocument(uri);
    const pos = doc.validatePosition(
        new vscode.Position(Math.max(0, (loc.line ?? 1) - 1), Math.max(0, (loc.column ?? 1) - 1))
    );
    await vscode.window.showTextDocument(doc, {
        viewColumn: editorColumnFor(panel),
        selection: new vscode.Range(pos, pos),
        preview: true,
    });
}
