/**
 * In-memory view of the projects and sessions that matter to this window:
 * one project per workspace folder (`POST /projects {root}`), or every
 * project when no folder is open. Kept fresh by `/sessions/stream` events
 * plus debounced re-fetches.
 */
import * as vscode from "vscode";
import {
    ApiError,
    ChatSummary,
    CodeAgentsClient,
    Project,
    SessionStatus,
    SessionStreamEvent,
} from "./api";
import { countSessions, SessionCounts, sortChats } from "./format";
import { isInside } from "./paths";

export interface ProjectGroup {
    /** Synthetic (id "") when the project could not be resolved. */
    project: Project;
    folder?: vscode.WorkspaceFolder;
    chats: ChatSummary[];
    error?: string;
}

export interface ChatRef {
    chat: ChatSummary;
    group: ProjectGroup;
}

export interface StatusChange {
    chatId: string;
    projectId: string | null;
    previous: SessionStatus | undefined;
    status: SessionStatus;
}

export class SessionsModel implements vscode.Disposable {
    private groups: ProjectGroup[] = [];
    private source: "folders" | "all" = "folders";
    /** Status of every chat we heard about (also other projects), for counts. */
    private readonly statusByChat = new Map<string, SessionStatus>();
    private readonly projectByRoot = new Map<string, Project>();
    private readonly knownProjects = new Map<string, Project>();
    private refreshing: Promise<void> | undefined;
    private refreshAgain = false;
    private readonly projectTimers = new Map<string, NodeJS.Timeout>();
    private pollTimer: NodeJS.Timeout | undefined;
    private _lastError: string | undefined;
    private _loaded = false;

    private readonly _onDidChange = new vscode.EventEmitter<void>();
    readonly onDidChange = this._onDidChange.event;
    private readonly _onDidChangeStatus = new vscode.EventEmitter<StatusChange>();
    readonly onDidChangeStatus = this._onDidChangeStatus.event;
    private readonly _onDidChangeTitle = new vscode.EventEmitter<{ chatId: string; title: string }>();
    readonly onDidChangeTitle = this._onDidChangeTitle.event;

    constructor(
        private readonly client: CodeAgentsClient,
        private readonly log: vscode.LogOutputChannel
    ) {}

    dispose(): void {
        this.stopPolling();
        for (const t of this.projectTimers.values()) {
            clearTimeout(t);
        }
        this.projectTimers.clear();
        this._onDidChange.dispose();
        this._onDidChangeStatus.dispose();
        this._onDidChangeTitle.dispose();
    }

    // ── queries ──

    get projectGroups(): readonly ProjectGroup[] {
        return this.groups;
    }

    /** "folders": groups come from workspace folders; "all": no folder open. */
    get groupSource(): "folders" | "all" {
        return this.source;
    }

    get lastError(): string | undefined {
        return this._lastError;
    }

    get loaded(): boolean {
        return this._loaded;
    }

    allChats(): ChatRef[] {
        const out: ChatRef[] = [];
        for (const group of this.groups) {
            for (const chat of group.chats) {
                out.push({ chat, group });
            }
        }
        return out;
    }

    findChat(chatId: string): ChatRef | undefined {
        for (const group of this.groups) {
            const chat = group.chats.find((c) => c.id === chatId);
            if (chat) {
                return { chat, group };
            }
        }
        return undefined;
    }

    groupForProject(projectId: string | null | undefined): ProjectGroup | undefined {
        return projectId ? this.groups.find((g) => g.project.id === projectId) : undefined;
    }

    /** The group whose folder contains `uri` (multi-root aware). */
    groupForUri(uri: vscode.Uri): ProjectGroup | undefined {
        const folder = vscode.workspace.getWorkspaceFolder(uri);
        if (folder) {
            const g = this.groups.find((x) => x.folder?.uri.toString() === folder.uri.toString());
            if (g) {
                return g;
            }
        }
        return this.groups.find((g) => g.project.root !== "" && isInside(uri.fsPath, g.project.root));
    }

    /** Project root for a project id; asks the server for projects we don't show. */
    async projectRoot(projectId: string | null | undefined): Promise<string | undefined> {
        if (!projectId) {
            return undefined;
        }
        const local = this.groupForProject(projectId)?.project ?? this.knownProjects.get(projectId);
        if (local) {
            return local.root;
        }
        try {
            for (const p of await this.client.listProjects()) {
                this.knownProjects.set(p.id, p);
            }
        } catch (err) {
            this.log.warn(`Could not list projects: ${String(err)}`);
        }
        return this.knownProjects.get(projectId)?.root;
    }

    counts(): SessionCounts {
        const counts = countSessions(this.statusByChat.values());
        for (const group of this.groups) {
            for (const chat of group.chats) {
                counts.unread += chat.inbox_unread;
            }
        }
        return counts;
    }

    // ── loading ──

    /** Forget cached projects (e.g. the server URL changed). */
    reset(): void {
        this.projectByRoot.clear();
        this.knownProjects.clear();
        this.statusByChat.clear();
        this.groups = [];
        this._loaded = false;
        this._onDidChange.fire();
    }

    /** Clear the view when the backend is down (the welcome view takes over). */
    markUnavailable(reason: string): void {
        this._lastError = reason;
        if (this.groups.length) {
            this.groups = [];
            this._onDidChange.fire();
        }
    }

    /** Single-flight full reload; concurrent callers share one pass. */
    refreshAll(): Promise<void> {
        if (this.refreshing) {
            this.refreshAgain = true;
            return this.refreshing;
        }
        this.refreshing = (async () => {
            try {
                do {
                    this.refreshAgain = false;
                    await this.doRefreshAll();
                } while (this.refreshAgain);
            } finally {
                this.refreshing = undefined;
            }
        })();
        return this.refreshing;
    }

    private async doRefreshAll(): Promise<void> {
        const folders = (vscode.workspace.workspaceFolders ?? []).filter((f) => f.uri.scheme === "file");
        let groups: ProjectGroup[];
        try {
            if (folders.length > 0) {
                this.source = "folders";
                groups = await Promise.all(folders.map((f) => this.groupForFolder(f)));
            } else {
                this.source = "all";
                const projects = await this.client.listProjects();
                groups = projects.map((project) => ({ project, chats: [] }));
            }
            await Promise.all(groups.filter((g) => g.project.id).map((g) => this.loadChats(g)));
            this._lastError = undefined;
        } catch (err) {
            this._lastError = err instanceof Error ? err.message : String(err);
            this.log.warn(`Refresh failed: ${this._lastError}`);
            if (err instanceof ApiError && err.isNetwork) {
                this.groups = [];
                this._onDidChange.fire();
            }
            return;
        }
        for (const g of groups) {
            if (g.project.id) {
                this.knownProjects.set(g.project.id, g.project);
            }
        }
        this.groups = groups;
        this._loaded = true;
        this._onDidChange.fire();
    }

    private async groupForFolder(folder: vscode.WorkspaceFolder): Promise<ProjectGroup> {
        const root = folder.uri.fsPath;
        let project = this.projectByRoot.get(root);
        if (!project) {
            try {
                project = await this.client.ensureProject(root);
                this.projectByRoot.set(root, project);
            } catch (err) {
                if (err instanceof ApiError && err.isNetwork) {
                    throw err;
                }
                const message = err instanceof Error ? err.message : String(err);
                return {
                    project: { id: "", name: folder.name, root, created_at: "", updated_at: "" },
                    folder,
                    chats: [],
                    error: `Could not register project: ${message}`,
                };
            }
        }
        return { project, folder, chats: [] };
    }

    private async loadChats(group: ProjectGroup): Promise<void> {
        try {
            const chats = sortChats(await this.client.listProjectChats(group.project.id));
            group.chats = chats;
            group.error = undefined;
            for (const c of chats) {
                this.statusByChat.set(c.id, c.status);
            }
        } catch (err) {
            if (err instanceof ApiError && err.isNetwork) {
                throw err;
            }
            if (err instanceof ApiError && err.isNotFound) {
                // Project vanished server-side: re-register on the next pass.
                this.projectByRoot.delete(group.project.root);
            }
            group.error = err instanceof Error ? err.message : String(err);
        }
    }

    /** Debounced re-fetch of one project's chats. Unknown project → full refresh. */
    scheduleProjectRefresh(projectId: string | null | undefined, delayMs = 400): void {
        const key = projectId ?? "*";
        const existing = this.projectTimers.get(key);
        if (existing) {
            clearTimeout(existing);
        }
        this.projectTimers.set(
            key,
            setTimeout(() => {
                this.projectTimers.delete(key);
                const group = this.groupForProject(projectId);
                if (!group) {
                    void this.refreshAll();
                    return;
                }
                void this.loadChats(group)
                    .then(() => this._onDidChange.fire())
                    .catch((err) => this.log.warn(`Project refresh failed: ${String(err)}`));
            }, delayMs)
        );
    }

    /** Fallback when the server has no `/sessions/stream`. */
    startPolling(intervalMs: number): void {
        if (this.pollTimer) {
            return;
        }
        this.log.info(`Polling sessions every ${intervalMs / 1000}s (no live stream)`);
        this.pollTimer = setInterval(() => void this.refreshAll(), intervalMs);
    }

    stopPolling(): void {
        if (this.pollTimer) {
            clearInterval(this.pollTimer);
            this.pollTimer = undefined;
        }
    }

    // ── mutations (stream + local actions) ──

    applyEvent(ev: SessionStreamEvent): void {
        switch (ev.type) {
            case "ping":
                return;
            case "session_status": {
                const previous = this.statusByChat.get(ev.chat_id);
                this.statusByChat.set(ev.chat_id, ev.status);
                const ref = this.findChat(ev.chat_id);
                if (ref) {
                    const prevChat = ref.chat.status;
                    ref.chat.status = ev.status;
                    if (prevChat !== ev.status) {
                        this._onDidChange.fire();
                    }
                    // A finished run changes last_model / ordering / inbox: re-fetch.
                    if (ev.status !== "running") {
                        this.scheduleProjectRefresh(ref.group.project.id, 600);
                    }
                } else if (this.groupForProject(ev.project_id)) {
                    this.scheduleProjectRefresh(ev.project_id);
                } else {
                    this._onDidChange.fire(); // counts in the status bar
                }
                if (previous !== ev.status) {
                    this._onDidChangeStatus.fire({
                        chatId: ev.chat_id,
                        projectId: ev.project_id ?? ref?.group.project.id ?? null,
                        previous,
                        status: ev.status,
                    });
                }
                return;
            }
            case "inbox": {
                const ref = this.findChat(ev.chat_id);
                if (ref) {
                    ref.chat.inbox_unread += 1;
                    this._onDidChange.fire();
                    this.scheduleProjectRefresh(ref.group.project.id, 800);
                }
                return;
            }
            case "chat_updated": {
                const ref = this.findChat(ev.chat_id);
                if (ref && ev.title !== null && ref.chat.title !== ev.title) {
                    ref.chat.title = ev.title;
                    this._onDidChange.fire();
                }
                if (ev.title !== null) {
                    this._onDidChangeTitle.fire({ chatId: ev.chat_id, title: ev.title });
                }
                if (!ref) {
                    if (this.groupForProject(ev.project_id)) {
                        this.scheduleProjectRefresh(ev.project_id);
                    }
                } else if (ev.project_id && ev.project_id !== ref.group.project.id) {
                    void this.refreshAll(); // moved between projects
                } else {
                    this.scheduleProjectRefresh(ref.group.project.id, 800);
                }
                return;
            }
        }
    }

    upsertChat(chat: ChatSummary): void {
        const ref = this.findChat(chat.id);
        if (ref) {
            Object.assign(ref.chat, chat);
        } else {
            const group = this.groupForProject(chat.project_id);
            if (!group) {
                void this.refreshAll();
                return;
            }
            group.chats = [chat, ...group.chats];
        }
        this.statusByChat.set(chat.id, chat.status);
        this._onDidChange.fire();
    }

    setStatus(chatId: string, status: SessionStatus): void {
        const ref = this.findChat(chatId);
        const previous = this.statusByChat.get(chatId);
        this.statusByChat.set(chatId, status);
        if (ref) {
            ref.chat.status = status;
        }
        if (previous !== status) {
            this._onDidChange.fire();
        }
    }

    setTitle(chatId: string, title: string): void {
        const ref = this.findChat(chatId);
        if (ref) {
            ref.chat.title = title;
            this._onDidChange.fire();
        }
        this._onDidChangeTitle.fire({ chatId, title });
    }

    removeChat(chatId: string): void {
        this.statusByChat.delete(chatId);
        for (const g of this.groups) {
            const before = g.chats.length;
            g.chats = g.chats.filter((c) => c.id !== chatId);
            if (g.chats.length !== before) {
                this._onDidChange.fire();
            }
        }
    }
}
