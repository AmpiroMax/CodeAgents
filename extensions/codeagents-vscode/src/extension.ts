/**
 * CodeAgents for VS Code / Cursor.
 *
 *  - Activity bar "CodeAgents" → "Sessions" tree (live via /sessions/stream)
 *  - One editor panel per session (GUI embed mode), several side by side
 *  - Backend health in the status bar; Start/Stop Backend
 *  - Editor → session: send selection / ask about file / forward messages
 *  - Code actions on a selection: Explain / Fix / Write tests
 *  - Inline completions from a local FIM model via Ollama (not the backend)
 */
import * as vscode from "vscode";
import { CodeAgentsClient } from "./api";
import { BackendManager, BackendMonitor, readSettings } from "./backend";
import { SelectionCodeActionProvider } from "./codeActions";
import { openFileFromGui, registerCommands, Services } from "./commands";
import { InlineCompletionController } from "./inline";
import { SessionsModel } from "./model";
import { SESSION_VIEW_TYPE, SessionPanelManager } from "./panels";
import { StatusBarController } from "./statusBar";
import { SessionsStream } from "./stream";
import { SessionsTreeProvider } from "./tree";

export function activate(context: vscode.ExtensionContext): void {
    const log = vscode.window.createOutputChannel("CodeAgents", { log: true });
    const backendOutput = vscode.window.createOutputChannel("CodeAgents Backend");
    context.subscriptions.push(log, backendOutput);
    void vscode.commands.executeCommand("setContext", "codeagents.backendUp", false);

    const client = new CodeAgentsClient(() => readSettings().serverUrl);
    const monitor = new BackendMonitor(client, log);
    const model = new SessionsModel(client, log);
    const backend = new BackendManager(context, monitor, log, backendOutput);
    context.subscriptions.push(monitor, model, backend);

    // Late-bound so the panel host can reach the services bag.
    let services: Services | undefined;
    const panels = new SessionPanelManager(context.extensionUri, {
        serverUrl: () => readSettings().serverUrl,
        log,
        openFile: async (msg, state, panel) => {
            if (services) {
                await openFileFromGui(services, msg, state, panel);
            }
        },
    });
    context.subscriptions.push(panels, vscode.window.registerWebviewPanelSerializer(SESSION_VIEW_TYPE, panels));

    services = { client, model, panels, backend, monitor, log, settings: readSettings };
    registerCommands(context, services);

    // ── editor: code actions and inline completions ──
    const completions = new InlineCompletionController(log);
    context.subscriptions.push(
        vscode.languages.registerCodeActionsProvider(
            [{ scheme: "file" }, { scheme: "untitled" }],
            new SelectionCodeActionProvider(),
            SelectionCodeActionProvider.metadata
        ),
        completions,
        vscode.languages.registerInlineCompletionItemProvider({ pattern: "**" }, completions)
    );

    // ── tree ──
    const tree = new SessionsTreeProvider(model, (id) => panels.has(id));
    const treeView = vscode.window.createTreeView("codeagents.sessions", {
        treeDataProvider: tree,
        showCollapseAll: true,
    });
    context.subscriptions.push(tree, treeView, panels.onDidChangePanels(() => tree.refresh()));
    const updateBadge = (): void => {
        const c = model.counts();
        const value = c.unread + c.awaiting;
        treeView.badge =
            value > 0
                ? { value, tooltip: `${c.awaiting} awaiting approval, ${c.unread} unread inbox message(s)` }
                : undefined;
    };
    context.subscriptions.push(model.onDidChange(updateBadge));

    // ── status bar ──
    context.subscriptions.push(new StatusBarController(monitor, model, () => readSettings().serverUrl));

    // ── live updates ──
    let streamWasOpen = false;
    const stream = new SessionsStream({
        open: (handlers) => client.openSessionsStream(handlers),
        onEvent: (ev) => model.applyEvent(ev),
        log: (m) => log.info(m),
        onStateChange: (state) => {
            log.debug(`sessions stream: ${state}`);
            if (state === "open") {
                model.stopPolling();
                if (streamWasOpen) {
                    void model.refreshAll(); // reconnected: catch up on missed events
                }
                streamWasOpen = true;
            } else if (state === "unsupported") {
                model.startPolling(10_000);
            } else if (state === "waiting") {
                monitor.checkSoon();
            }
        },
    });
    context.subscriptions.push({ dispose: () => stream.stop() });

    let wasDown = false;
    context.subscriptions.push(
        monitor.onDidChange((up) => {
            if (up) {
                void model.refreshAll();
                stream.kick();
                if (wasDown) {
                    panels.reloadAll(true); // panels that showed a connection error
                }
            } else {
                wasDown = true;
                stream.stop();
                model.stopPolling();
                model.markUnavailable(monitor.lastError ?? "backend not reachable");
            }
        })
    );

    // Titles: tree is handled by the model; panels follow chat_updated / rename.
    context.subscriptions.push(model.onDidChangeTitle(({ chatId, title }) => panels.setTitle(chatId, title)));

    // Approval prompts for sessions that are not on screen.
    context.subscriptions.push(
        model.onDidChangeStatus((change) => {
            if (change.status !== "awaiting_approval" || !readSettings().notifyOnApproval) {
                return;
            }
            const ref = model.findChat(change.chatId);
            if (!ref || panels.isVisible(change.chatId)) {
                return;
            }
            void vscode.window
                .showInformationMessage(`CodeAgents: «${ref.chat.title}» is waiting for your approval.`, "Open Session")
                .then((pick) => {
                    if (pick) {
                        void panels.open(ref.chat, {
                            column: panels.has(ref.chat.id) ? undefined : vscode.ViewColumn.Beside,
                        });
                    }
                });
        })
    );

    // ── configuration / workspace changes ──
    let lastFocusRefresh = 0;
    context.subscriptions.push(
        vscode.workspace.onDidChangeConfiguration((e) => {
            if (e.affectsConfiguration("codeagents.serverUrl")) {
                log.info(`Server URL changed to ${readSettings().serverUrl}`);
                stream.stop();
                model.reset();
                void panels.rerenderAll();
                void monitor.check().then((up) => {
                    if (up) {
                        void model.refreshAll();
                        stream.kick();
                    }
                });
            }
        }),
        vscode.workspace.onDidChangeWorkspaceFolders(() => void model.refreshAll()),
        // Another window may have created sessions; the contract has no
        // "chat created/deleted" event, so catch up when this window gets focus.
        vscode.window.onDidChangeWindowState((state) => {
            const now = Date.now();
            if (state.focused && monitor.up && now - lastFocusRefresh > 5_000) {
                lastFocusRefresh = now;
                void model.refreshAll();
            }
        }),
        vscode.workspace.onDidGrantWorkspaceTrust(() => void backend.updateOwnedContext())
    );

    monitor.start();
    void monitor.check().then(async (up) => {
        if (!up && readSettings().autoStartBackend && vscode.workspace.isTrusted) {
            if (await backend.start({ silentIfUp: true })) {
                await model.refreshAll();
            }
        }
    });
}

export function deactivate(): void {
    // Subscriptions are disposed by VS Code. The backend is intentionally left
    // running: it is detached and may serve other windows.
}
