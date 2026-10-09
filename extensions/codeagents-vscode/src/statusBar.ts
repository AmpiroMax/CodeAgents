/**
 * Status bar: "CodeAgents ●" (green = backend up, red = down) plus running /
 * awaiting-approval counts. Click → quick actions.
 */
import * as vscode from "vscode";
import { BackendMonitor } from "./backend";
import { SessionsModel } from "./model";

export class StatusBarController implements vscode.Disposable {
    private readonly item: vscode.StatusBarItem;
    private readonly subs: vscode.Disposable[] = [];

    constructor(
        private readonly monitor: BackendMonitor,
        private readonly model: SessionsModel,
        private readonly serverUrl: () => string
    ) {
        this.item = vscode.window.createStatusBarItem("codeagents.status", vscode.StatusBarAlignment.Right, 100);
        this.item.name = "CodeAgents";
        this.item.command = "codeagents.showStatusMenu";
        this.subs.push(monitor.onDidChange(() => this.update()), model.onDidChange(() => this.update()));
        this.update();
        this.item.show();
    }

    dispose(): void {
        for (const s of this.subs) {
            s.dispose();
        }
        this.item.dispose();
    }

    update(): void {
        const up = this.monitor.up;
        const known = this.monitor.known;
        const counts = this.model.counts();
        let text = "CodeAgents ●";
        if (up && counts.running > 0) {
            text += ` $(sync~spin) ${counts.running}`;
        }
        if (up && counts.awaiting > 0) {
            text += ` $(bell-dot) ${counts.awaiting}`;
        }
        this.item.text = text;
        this.item.color = new vscode.ThemeColor(!known ? "disabledForeground" : up ? "charts.green" : "charts.red");

        const md = new vscode.MarkdownString(undefined, true);
        md.appendMarkdown(`**CodeAgents** — ${!known ? "checking…" : up ? "backend running" : "backend not reachable"}\n\n`);
        md.appendMarkdown(`\`${this.serverUrl()}\``);
        if (up && this.monitor.version) {
            md.appendMarkdown(` · v${this.monitor.version}`);
        }
        if (up) {
            md.appendMarkdown(
                `\n\n$(sync) ${counts.running} running · $(bell) ${counts.awaiting} awaiting approval · $(mail) ${counts.unread} unread`
            );
        } else if (known && this.monitor.lastError) {
            md.appendMarkdown(`\n\n${this.monitor.lastError.replace(/[*_`[\]]/g, "")}`);
        }
        md.appendMarkdown("\n\nClick for actions");
        this.item.tooltip = md;
        this.item.accessibilityInformation = {
            label: `CodeAgents ${up ? "running" : "not reachable"}, ${counts.running} sessions running`,
        };
    }
}
