/**
 * Session panels ("windows"): one WebviewPanel per chat in the editor area,
 * hosting the GUI in embed mode. Panels survive reloads via the serializer.
 */
import * as vscode from "vscode";
import {
    buildEmbedUrl,
    isLoopbackHost,
    makeNonce,
    parsePanelState,
    renderSessionHtml,
    SessionPanelState,
    urlPort,
} from "./embed";

export const SESSION_VIEW_TYPE = "codeagents.session";

export interface ChatIdentity {
    id: string;
    project_id: string | null;
    title: string;
}

export interface OpenOptions {
    /** Where to show a panel that is not open yet (default: active group). */
    column?: vscode.ViewColumn;
    preserveFocus?: boolean;
    /** Move an already-open panel to `column` instead of revealing it in place. */
    moveIfOpen?: boolean;
}

export interface GuiOpenFileMessage {
    type: "openFile";
    path?: unknown;
    line?: unknown;
    column?: unknown;
}

export interface PanelHost {
    serverUrl(): string;
    openFile(msg: GuiOpenFileMessage, state: SessionPanelState, panel: vscode.WebviewPanel): Promise<void>;
    log: vscode.LogOutputChannel;
}

class SessionPanel {
    webviewReady = false;
    guiReady = false;
    private readonly outbox: unknown[] = [];

    constructor(readonly panel: vscode.WebviewPanel, public state: SessionPanelState) {}

    post(msg: unknown): void {
        if (this.webviewReady) {
            void this.panel.webview.postMessage(msg);
        } else {
            this.outbox.push(msg);
        }
    }

    flush(): void {
        const queued = this.outbox.splice(0);
        for (const m of queued) {
            void this.panel.webview.postMessage(m);
        }
    }
}

export class SessionPanelManager implements vscode.WebviewPanelSerializer, vscode.Disposable {
    private readonly panels = new Map<string, SessionPanel>();
    private lastActive: string | undefined;
    private readonly _onDidChangePanels = new vscode.EventEmitter<void>();
    readonly onDidChangePanels = this._onDidChangePanels.event;

    constructor(private readonly extensionUri: vscode.Uri, private readonly host: PanelHost) {}

    dispose(): void {
        // Panels are not closed here: on window reload VS Code persists them and
        // hands them back to deserializeWebviewPanel.
        this.panels.clear();
        this._onDidChangePanels.dispose();
    }

    has(chatId: string): boolean {
        return this.panels.has(chatId);
    }

    isVisible(chatId: string): boolean {
        return this.panels.get(chatId)?.panel.visible === true;
    }

    /** Chat id of the session panel that was focused most recently. */
    get lastActiveChatId(): string | undefined {
        return this.lastActive && this.panels.has(this.lastActive) ? this.lastActive : undefined;
    }

    openChatIds(): string[] {
        return [...this.panels.keys()];
    }

    async open(chat: ChatIdentity, opts: OpenOptions = {}): Promise<vscode.WebviewPanel> {
        const existing = this.panels.get(chat.id);
        if (existing) {
            existing.panel.reveal(opts.moveIfOpen ? opts.column : undefined, opts.preserveFocus ?? false);
            return existing.panel;
        }
        const serverUrl = this.host.serverUrl();
        const panel = vscode.window.createWebviewPanel(
            SESSION_VIEW_TYPE,
            chat.title,
            { viewColumn: opts.column ?? vscode.ViewColumn.Active, preserveFocus: opts.preserveFocus ?? false },
            {
                ...this.webviewOptions(serverUrl),
                retainContextWhenHidden: true,
                enableFindWidget: false,
            }
        );
        await this.attach(panel, { chatId: chat.id, projectId: chat.project_id, title: chat.title });
        return panel;
    }

    openInPlaceOrBeside(chat: ChatIdentity): Promise<vscode.WebviewPanel> {
        return this.open(chat, { column: this.has(chat.id) ? undefined : vscode.ViewColumn.Beside });
    }

    /** WebviewPanelSerializer: restore panels after a window reload. */
    async deserializeWebviewPanel(panel: vscode.WebviewPanel, rawState: unknown): Promise<void> {
        const state = parsePanelState(rawState);
        if (!state || this.panels.has(state.chatId)) {
            panel.dispose();
            return;
        }
        panel.webview.options = this.webviewOptions(this.host.serverUrl());
        await this.attach(panel, state);
    }

    setTitle(chatId: string, title: string): void {
        const p = this.panels.get(chatId);
        if (!p || p.state.title === title) {
            return;
        }
        p.panel.title = title;
        p.state = { ...p.state, title };
        p.post({ type: "setState", state: p.state });
    }

    /** Append text to the session's composer (GUI `insertText`). */
    insertText(chatId: string, text: string): boolean {
        const p = this.panels.get(chatId);
        if (!p) {
            return false;
        }
        p.post({ type: "insertText", text });
        return true;
    }

    close(chatId: string): void {
        this.panels.get(chatId)?.panel.dispose();
    }

    /** Reload iframes, e.g. after the backend came up. */
    reloadAll(onlyNotReady: boolean): void {
        for (const p of this.panels.values()) {
            if (!onlyNotReady || !p.guiReady) {
                p.guiReady = false;
                p.post({ type: "reload" });
            }
        }
    }

    /** Re-render every panel (server URL changed: new origin, new CSP). */
    async rerenderAll(): Promise<void> {
        for (const p of this.panels.values()) {
            p.panel.webview.options = this.webviewOptions(this.host.serverUrl());
            p.webviewReady = false;
            p.guiReady = false;
            p.panel.webview.html = await this.html(p.panel.webview, p.state);
        }
    }

    private webviewOptions(serverUrl: string): vscode.WebviewOptions {
        const portMapping: vscode.WebviewPortMapping[] = [];
        try {
            const u = new URL(serverUrl);
            if (isLoopbackHost(u.hostname)) {
                const port = urlPort(serverUrl);
                portMapping.push({ webviewPort: port, extensionHostPort: port });
            }
        } catch {
            /* invalid URL: surfaced elsewhere */
        }
        return {
            enableScripts: true,
            localResourceRoots: [vscode.Uri.joinPath(this.extensionUri, "media")],
            portMapping,
        };
    }

    private async html(webview: vscode.Webview, state: SessionPanelState): Promise<string> {
        const serverUrl = this.host.serverUrl().trim().replace(/\/+$/, "");
        // asExternalUri makes localhost reachable in remote / web setups (no-op locally).
        let base = serverUrl;
        try {
            const ext = await vscode.env.asExternalUri(vscode.Uri.parse(serverUrl));
            base = ext.toString(true).replace(/\/+$/, "");
        } catch (err) {
            this.host.log.warn(`asExternalUri failed for ${serverUrl}: ${String(err)}`);
        }
        return renderSessionHtml({
            frameSrc: buildEmbedUrl(base, state.projectId, state.chatId),
            cspSource: webview.cspSource,
            nonce: makeNonce(),
            state,
            serverUrl,
        });
    }

    private async attach(panel: vscode.WebviewPanel, state: SessionPanelState): Promise<void> {
        const entry = new SessionPanel(panel, state);
        this.panels.set(state.chatId, entry);
        panel.title = state.title;
        panel.iconPath = {
            light: vscode.Uri.joinPath(this.extensionUri, "media", "session-light.svg"),
            dark: vscode.Uri.joinPath(this.extensionUri, "media", "session-dark.svg"),
        };
        if (panel.active) {
            this.lastActive = state.chatId;
        }

        const subs: vscode.Disposable[] = [];
        subs.push(
            panel.webview.onDidReceiveMessage((msg: unknown) => void this.onMessage(entry, msg)),
            panel.onDidChangeViewState((e) => {
                if (e.webviewPanel.active) {
                    this.lastActive = entry.state.chatId;
                }
            }),
            panel.onDidDispose(() => {
                for (const s of subs) {
                    s.dispose();
                }
                if (this.panels.get(entry.state.chatId) === entry) {
                    this.panels.delete(entry.state.chatId);
                    this._onDidChangePanels.fire();
                }
            })
        );
        panel.webview.html = await this.html(panel.webview, state);
        this._onDidChangePanels.fire();
    }

    private async onMessage(entry: SessionPanel, raw: unknown): Promise<void> {
        if (typeof raw !== "object" || raw === null) {
            return;
        }
        const msg = raw as { source?: unknown; type?: unknown; message?: unknown };
        if (msg.source === "webview") {
            if (msg.type === "webviewReady") {
                entry.webviewReady = true;
                entry.flush();
            } else if (msg.type === "startBackend") {
                await vscode.commands.executeCommand("codeagents.startBackend");
            }
            return;
        }
        if (msg.source !== "gui" || typeof msg.message !== "object" || msg.message === null) {
            return;
        }
        const gui = msg.message as { type?: unknown };
        switch (gui.type) {
            case "ready":
                entry.guiReady = true;
                return;
            case "openFile":
                try {
                    await this.host.openFile(gui as GuiOpenFileMessage, entry.state, entry.panel);
                } catch (err) {
                    void vscode.window.showErrorMessage(`CodeAgents: could not open file: ${String(err)}`);
                }
                return;
            default:
                this.host.log.debug(`GUI message ignored: ${JSON.stringify(gui).slice(0, 200)}`);
        }
    }
}
