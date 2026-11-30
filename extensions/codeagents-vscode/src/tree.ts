/**
 * "Sessions" tree: chats of the workspace's project(s). A single-folder
 * workspace lists chats at the top level; multi-root (or no folder) groups
 * them by project.
 */
import * as os from "os";
import * as vscode from "vscode";
import { MODE_LABELS, type ChatSummary } from "./api";
import {
    formatRelativeTime,
    sessionContextValue,
    sessionDescription,
    statusPresentation,
} from "./format";
import { ProjectGroup, SessionsModel } from "./model";

export type SessionNode =
    | { kind: "group"; group: ProjectGroup }
    | { kind: "session"; chat: ChatSummary; group: ProjectGroup }
    | { kind: "info"; group: ProjectGroup; label: string; icon: string; isError: boolean };

export function isSessionNode(v: unknown): v is Extract<SessionNode, { kind: "session" }> {
    return typeof v === "object" && v !== null && (v as SessionNode).kind === "session";
}

export function isGroupNode(v: unknown): v is Extract<SessionNode, { kind: "group" | "info" }> {
    const k = typeof v === "object" && v !== null ? (v as SessionNode).kind : undefined;
    return k === "group" || k === "info";
}

function tildify(p: string): string {
    const home = os.homedir();
    return home && (p === home || p.startsWith(home + "/")) ? "~" + p.slice(home.length) : p;
}

export class SessionsTreeProvider implements vscode.TreeDataProvider<SessionNode>, vscode.Disposable {
    private readonly _onDidChangeTreeData = new vscode.EventEmitter<SessionNode | undefined | void>();
    readonly onDidChangeTreeData = this._onDidChangeTreeData.event;
    private readonly sub: vscode.Disposable;

    constructor(private readonly model: SessionsModel, private readonly isOpen: (chatId: string) => boolean) {
        this.sub = model.onDidChange(() => this._onDidChangeTreeData.fire());
    }

    dispose(): void {
        this.sub.dispose();
        this._onDidChangeTreeData.dispose();
    }

    /** Re-render (e.g. a panel opened/closed and the "open" marker changed). */
    refresh(): void {
        this._onDidChangeTreeData.fire();
    }

    getChildren(node?: SessionNode): SessionNode[] {
        if (!node) {
            const groups = this.model.projectGroups;
            if (groups.length === 0) {
                return []; // welcome view
            }
            const only = groups[0];
            if (groups.length === 1 && only && this.model.groupSource === "folders") {
                return only.error ? [this.errorNode(only)] : this.sessionNodes(only);
            }
            return groups.map((group) => ({ kind: "group", group }));
        }
        if (node.kind !== "group") {
            return [];
        }
        const g = node.group;
        if (g.error) {
            return [this.errorNode(g)];
        }
        if (g.chats.length === 0) {
            return [{ kind: "info", group: g, label: "No sessions yet — click + to start one", icon: "info", isError: false }];
        }
        return this.sessionNodes(g);
    }

    private sessionNodes(group: ProjectGroup): SessionNode[] {
        return group.chats.map((chat) => ({ kind: "session", chat, group }));
    }

    private errorNode(group: ProjectGroup): SessionNode {
        return { kind: "info", group, label: group.error ?? "Error", icon: "warning", isError: true };
    }

    getTreeItem(node: SessionNode): vscode.TreeItem {
        switch (node.kind) {
            case "group":
                return this.groupItem(node.group);
            case "session":
                return this.sessionItem(node.chat, node.group);
            case "info": {
                const item = new vscode.TreeItem(node.label, vscode.TreeItemCollapsibleState.None);
                item.iconPath = new vscode.ThemeIcon(
                    node.icon,
                    node.isError ? new vscode.ThemeColor("list.warningForeground") : undefined
                );
                item.tooltip = node.label;
                if (node.isError) {
                    item.command = { command: "codeagents.refresh", title: "Retry" };
                } else if (node.group.project.id) {
                    item.contextValue = "project";
                    item.command = { command: "codeagents.newSession", title: "New Session", arguments: [node] };
                }
                return item;
            }
        }
    }

    private groupItem(group: ProjectGroup): vscode.TreeItem {
        const label = group.folder?.name ?? group.project.name;
        const item = new vscode.TreeItem(label, vscode.TreeItemCollapsibleState.Expanded);
        item.id = `project:${group.project.id || group.project.root}`;
        item.description = tildify(group.project.root);
        item.iconPath = new vscode.ThemeIcon(group.error ? "warning" : "root-folder");
        item.contextValue = group.project.id ? "project" : "project.unresolved";
        const running = group.chats.filter((c) => c.status === "running").length;
        item.tooltip = new vscode.MarkdownString(
            `**${escapeMd(label)}**\n\n${code(group.project.root)}\n\n${group.chats.length} session(s)` +
                (running ? `, ${running} running` : "")
        );
        return item;
    }

    private sessionItem(chat: ChatSummary, group: ProjectGroup): vscode.TreeItem {
        const item = new vscode.TreeItem(chat.title, vscode.TreeItemCollapsibleState.None);
        item.id = `chat:${chat.id}`;
        const p = statusPresentation(chat);
        item.iconPath = new vscode.ThemeIcon(p.icon, p.color ? new vscode.ThemeColor(p.color) : undefined);
        item.description = sessionDescription(chat);
        item.contextValue = sessionContextValue(chat.status);
        const updated = formatRelativeTime(chat.updated_at);
        const open = this.isOpen(chat.id);
        const md = new vscode.MarkdownString(undefined, true);
        md.appendMarkdown(`**${escapeMd(chat.title)}**\n\n`);
        md.appendMarkdown(`$(${p.icon.replace("~spin", "")}) ${escapeMd(p.label)}`);
        if (chat.inbox_unread > 0 && chat.status !== "idle") {
            md.appendMarkdown(` · $(mail) ${chat.inbox_unread} unread`);
        }
        md.appendMarkdown(`\n\nMode: \`${MODE_LABELS[chat.mode]}\``);
        if (chat.last_model) {
            md.appendMarkdown(` · Model: ${code(chat.last_model)}`);
        }
        if (updated) {
            md.appendMarkdown(`\n\nUpdated ${updated}`);
        }
        md.appendMarkdown(`\n\nProject: ${escapeMd(group.project.name)}${open ? " · open in a panel" : ""}`);
        md.appendMarkdown(`\n\n${code(chat.id)}`);
        item.tooltip = md;
        item.accessibilityInformation = { label: `${chat.title}, ${p.label}, ${MODE_LABELS[chat.mode]}` };
        item.command = { command: "codeagents.openSession", title: "Open Session", arguments: [{ kind: "session", chat, group }] };
        return item;
    }
}

function code(s: string): string {
    return "`" + s.replace(/`/g, "'") + "`";
}

function escapeMd(s: string): string {
    return s.replace(/[\\`*_{}[\]()#+\-.!|<>]/g, (c) => `\\${c}`);
}
