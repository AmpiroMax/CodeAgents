/**
 * Backend lifecycle: health monitoring and "Start/Stop Backend".
 *
 * The backend is spawned detached with its output redirected to a log file
 * (so it outlives this window and keeps serving other windows); the file is
 * tailed into the "CodeAgents Backend" output channel.
 */
import { execFileSync, spawn } from "child_process";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import * as vscode from "vscode";
import { CodeAgentsClient } from "./api";
import { buildLaunchSpec, hostAndPort, inferRepoFromExecutable, mergeNoProxy } from "./launch";

export interface Settings {
    serverUrl: string;
    repoPath: string;
    backendCommand: string;
    autoStartBackend: boolean;
    notifyOnApproval: boolean;
}

export const DEFAULT_SERVER_URL = "http://127.0.0.1:8765";

export function readSettings(): Settings {
    const c = vscode.workspace.getConfiguration("codeagents");
    const serverUrl = (c.get<string>("serverUrl") ?? "").trim() || DEFAULT_SERVER_URL;
    return {
        serverUrl,
        repoPath: (c.get<string>("repoPath") ?? "").trim(),
        backendCommand: (c.get<string>("backendCommand") ?? "").trim(),
        autoStartBackend: c.get<boolean>("autoStartBackend") ?? false,
        notifyOnApproval: c.get<boolean>("notifyOnApproval") ?? true,
    };
}

// ── health ──────────────────────────────────────────────────────────────

export class BackendMonitor implements vscode.Disposable {
    private _up: boolean | undefined;
    private _version: string | undefined;
    private _lastError: string | undefined;
    private downSince = Date.now();
    private timer: NodeJS.Timeout | undefined;
    private soonTimer: NodeJS.Timeout | undefined;
    private disposed = false;
    private inflight: Promise<boolean> | undefined;
    private readonly _onDidChange = new vscode.EventEmitter<boolean>();
    /** Fires on up/down transitions (and on the first check). */
    readonly onDidChange = this._onDidChange.event;

    constructor(private readonly client: CodeAgentsClient, private readonly log: vscode.LogOutputChannel) {}

    get up(): boolean {
        return this._up === true;
    }

    get known(): boolean {
        return this._up !== undefined;
    }

    get version(): string | undefined {
        return this._version;
    }

    get lastError(): string | undefined {
        return this._lastError;
    }

    start(): void {
        void this.check().finally(() => this.schedule());
    }

    dispose(): void {
        this.disposed = true;
        if (this.timer) {
            clearTimeout(this.timer);
        }
        if (this.soonTimer) {
            clearTimeout(this.soonTimer);
        }
        this._onDidChange.dispose();
    }

    check(): Promise<boolean> {
        if (!this.inflight) {
            this.inflight = this.client
                .health()
                .then(
                    (h) => {
                        this._version = h.version;
                        this.set(h.ok, h.ok ? undefined : "health check returned ok=false");
                        return h.ok;
                    },
                    (err: unknown) => {
                        this.set(false, err instanceof Error ? err.message : String(err));
                        return false;
                    }
                )
                .finally(() => {
                    this.inflight = undefined;
                });
        }
        return this.inflight;
    }

    /** Debounced check, e.g. after a stream disconnect. */
    checkSoon(delayMs = 300): void {
        if (this.soonTimer) {
            clearTimeout(this.soonTimer);
        }
        this.soonTimer = setTimeout(() => {
            this.soonTimer = undefined;
            void this.check();
        }, delayMs);
    }

    /** Poll until healthy or the deadline passes. */
    async waitUntilUp(timeoutMs: number, token?: vscode.CancellationToken, intervalMs = 500): Promise<boolean> {
        const deadline = Date.now() + timeoutMs;
        while (Date.now() < deadline && !token?.isCancellationRequested) {
            if (await this.check()) {
                return true;
            }
            await new Promise((r) => setTimeout(r, intervalMs));
        }
        return false;
    }

    private schedule(): void {
        if (this.disposed) {
            return;
        }
        const ms = this.up ? 30_000 : Date.now() - this.downSince < 60_000 ? 5_000 : 15_000;
        this.timer = setTimeout(() => void this.check().finally(() => this.schedule()), ms);
    }

    private set(up: boolean, error: string | undefined): void {
        this._lastError = error;
        if (this._up === up) {
            return;
        }
        this._up = up;
        if (!up) {
            this.downSince = Date.now();
        }
        this.log.info(up ? `Backend is up (${this.client.baseUrl}, v${this._version ?? "?"})` : `Backend is down: ${error ?? "unknown"}`);
        void vscode.commands.executeCommand("setContext", "codeagents.backendUp", up);
        this._onDidChange.fire(up);
    }
}

// ── log tail ────────────────────────────────────────────────────────────

class LogTail implements vscode.Disposable {
    private offset: number;
    private reading = false;
    private readonly listener = (): void => void this.read();

    constructor(private readonly file: string, private readonly channel: vscode.OutputChannel, fromOffset: number) {
        this.offset = fromOffset;
        fs.watchFile(file, { interval: 700 }, this.listener);
        void this.read();
    }

    dispose(): void {
        fs.unwatchFile(this.file, this.listener);
    }

    private async read(): Promise<void> {
        if (this.reading) {
            return;
        }
        this.reading = true;
        try {
            const stat = await fs.promises.stat(this.file);
            if (stat.size < this.offset) {
                this.offset = 0; // truncated
            }
            if (stat.size > this.offset) {
                const fh = await fs.promises.open(this.file, "r");
                try {
                    const len = Math.min(stat.size - this.offset, 4 * 1024 * 1024);
                    const buf = Buffer.alloc(len);
                    const { bytesRead } = await fh.read(buf, 0, len, this.offset);
                    this.offset += bytesRead;
                    this.channel.append(buf.subarray(0, bytesRead).toString("utf8"));
                } finally {
                    await fh.close();
                }
            }
        } catch {
            /* file not there yet */
        } finally {
            this.reading = false;
        }
    }
}

// ── start / stop ────────────────────────────────────────────────────────

const OWNED_KEY = "codeagents.ownedBackend";

interface OwnedProcess {
    pid: number;
    startedAt: number;
    /** Executable name expected in the process command line. */
    marker: string;
}

function firstWord(command: string): string {
    const m = /^\s*(?:"([^"]+)"|'([^']+)'|(\S+))/.exec(command);
    const word = m?.[1] ?? m?.[2] ?? m?.[3] ?? "";
    return path.basename(word);
}

/**
 * Guard against PID reuse before signalling a process we think we started:
 * it must be younger than the last boot, alive, and (POSIX) look like ours.
 */
function processLooksOwned(rec: OwnedProcess): boolean {
    if (typeof rec.pid !== "number" || rec.pid <= 0 || typeof rec.startedAt !== "number") {
        return false;
    }
    if (Date.now() - rec.startedAt > os.uptime() * 1000 + 60_000) {
        return false; // recorded before the last reboot
    }
    try {
        process.kill(rec.pid, 0);
    } catch {
        return false;
    }
    if (process.platform === "win32") {
        return true;
    }
    try {
        const cmd = execFileSync("ps", ["-ww", "-o", "command=", "-p", String(rec.pid)], {
            encoding: "utf8",
            timeout: 2_000,
        });
        return cmd.includes("codeagents") || (rec.marker !== "" && cmd.includes(rec.marker));
    } catch {
        return false;
    }
}
const LOG_ROTATE_BYTES = 5 * 1024 * 1024;

export class BackendManager implements vscode.Disposable {
    private tail: LogTail | undefined;
    private starting = false;

    constructor(
        private readonly context: vscode.ExtensionContext,
        private readonly monitor: BackendMonitor,
        private readonly log: vscode.LogOutputChannel,
        private readonly backendOutput: vscode.OutputChannel
    ) {
        void this.updateOwnedContext();
    }

    dispose(): void {
        this.tail?.dispose();
    }

    get logFile(): string {
        return path.join(this.context.globalStorageUri.fsPath, "backend.log");
    }

    showLog(): void {
        this.ensureTail();
        this.backendOutput.show(true);
    }

    /** PID of a backend this extension started that is still alive. */
    ownedPid(): number | undefined {
        const rec = this.context.globalState.get<OwnedProcess>(OWNED_KEY);
        return rec && processLooksOwned(rec) ? rec.pid : undefined;
    }

    async updateOwnedContext(): Promise<void> {
        const pid = this.ownedPid();
        if (!pid && this.context.globalState.get<OwnedProcess>(OWNED_KEY)) {
            await this.context.globalState.update(OWNED_KEY, undefined);
        }
        await vscode.commands.executeCommand("setContext", "codeagents.backendOwned", pid !== undefined);
    }

    async start(opts: { silentIfUp?: boolean } = {}): Promise<boolean> {
        if (this.starting) {
            void vscode.window.showInformationMessage("CodeAgents backend is already starting…");
            return false;
        }
        if (!vscode.workspace.isTrusted) {
            void vscode.window.showWarningMessage(
                "CodeAgents: starting the backend is disabled in untrusted workspaces. Trust the workspace or start `codeagents serve` yourself."
            );
            return false;
        }
        const settings = readSettings();
        if (await this.monitor.check()) {
            if (!opts.silentIfUp) {
                void vscode.window.showInformationMessage(`CodeAgents backend is already running at ${settings.serverUrl}.`);
            }
            return true;
        }
        this.starting = true;
        try {
            return await this.spawnBackend(settings);
        } finally {
            this.starting = false;
        }
    }

    private async spawnBackend(initial: Settings): Promise<boolean> {
        let settings = initial;
        const workspaceFolder = pickWorkspaceFolder();
        let result = buildLaunchSpec({
            backendCommand: settings.backendCommand,
            repoPath: settings.repoPath,
            serverUrl: settings.serverUrl,
            workspaceFolder,
            platform: process.platform,
            exists: (p) => fs.existsSync(p),
        });
        if (!result.ok && result.reason === "not-configured") {
            if (!(await this.configure())) {
                return false;
            }
            settings = readSettings();
            result = buildLaunchSpec({
                backendCommand: settings.backendCommand,
                repoPath: settings.repoPath,
                serverUrl: settings.serverUrl,
                workspaceFolder,
                platform: process.platform,
                exists: (p) => fs.existsSync(p),
            });
        }
        if (!result.ok) {
            const pick = await vscode.window.showErrorMessage(`CodeAgents: ${result.message}`, "Configure Backend…", "Open Settings");
            if (pick === "Configure Backend…") {
                await this.configure();
            } else if (pick === "Open Settings") {
                await vscode.commands.executeCommand("workbench.action.openSettings", "codeagents");
            }
            return false;
        }
        for (const w of result.warnings) {
            void vscode.window.showWarningMessage(`CodeAgents: ${w}`);
        }

        const logFile = this.logFile;
        await fs.promises.mkdir(path.dirname(logFile), { recursive: true });
        let startOffset = 0;
        try {
            const st = await fs.promises.stat(logFile);
            startOffset = st.size > LOG_ROTATE_BYTES ? 0 : st.size;
            if (st.size > LOG_ROTATE_BYTES) {
                await fs.promises.truncate(logFile, 0);
            }
        } catch {
            /* new file */
        }
        const spec = result.spec;
        await fs.promises.appendFile(
            logFile,
            `\n=== ${new Date().toISOString()} starting: ${spec.display}\n=== cwd: ${workspaceFolder}\n`
        );
        this.tail?.dispose();
        this.tail = new LogTail(logFile, this.backendOutput, startOffset);
        this.backendOutput.show(true);

        const fd = fs.openSync(logFile, "a");
        const env = {
            ...process.env,
            PYTHONUNBUFFERED: "1",
            NO_PROXY: mergeNoProxy(process.env.NO_PROXY ?? process.env.no_proxy),
            no_proxy: mergeNoProxy(process.env.no_proxy ?? process.env.NO_PROXY),
        };
        let exited: { code: number | null; signal: NodeJS.Signals | null } | undefined;
        let spawnError: Error | undefined;
        try {
            const child =
                spec.kind === "shell"
                    ? spawn(spec.command, { cwd: workspaceFolder, env, shell: true, detached: true, stdio: ["ignore", fd, fd] })
                    : spawn(spec.file, spec.args, { cwd: workspaceFolder, env, detached: true, stdio: ["ignore", fd, fd] });
            child.on("error", (err) => (spawnError = err));
            child.on("exit", (code, signal) => (exited = { code, signal }));
            child.unref();
            if (child.pid) {
                const marker = spec.kind === "exec" ? path.basename(spec.file) : firstWord(spec.command);
                const rec: OwnedProcess = { pid: child.pid, startedAt: Date.now(), marker };
                await this.context.globalState.update(OWNED_KEY, rec);
            }
            this.log.info(`Started backend (pid ${child.pid ?? "?"}): ${spec.display}`);
        } finally {
            fs.closeSync(fd);
        }
        await this.updateOwnedContext();

        const ok = await vscode.window.withProgress(
            {
                location: vscode.ProgressLocation.Notification,
                title: "Starting CodeAgents backend…",
                cancellable: true,
            },
            async (_progress, token) => {
                const deadline = Date.now() + 90_000;
                while (Date.now() < deadline && !token.isCancellationRequested) {
                    if (spawnError || exited) {
                        return false;
                    }
                    if (await this.monitor.check()) {
                        return true;
                    }
                    await new Promise((r) => setTimeout(r, 600));
                }
                return false;
            }
        );
        if (ok) {
            vscode.window.setStatusBarMessage(`$(check) CodeAgents backend is running at ${settings.serverUrl}`, 5000);
            return true;
        }
        const why = spawnError
            ? `could not start: ${spawnError.message}`
            : exited
              ? `exited (code ${exited.code ?? "?"}${exited.signal ? `, ${exited.signal}` : ""})`
              : `did not answer ${settings.serverUrl}/health in time`;
        await this.updateOwnedContext();
        const pick = await vscode.window.showErrorMessage(`CodeAgents backend ${why}.`, "Show Log", "Configure Backend…");
        if (pick === "Show Log") {
            this.showLog();
        } else if (pick === "Configure Backend…") {
            await this.configure();
        }
        return false;
    }

    async stop(): Promise<void> {
        const pid = this.ownedPid();
        if (!pid) {
            await this.updateOwnedContext();
            void vscode.window.showInformationMessage(
                "CodeAgents: no backend started by this extension is running. Stop it where it was started (terminal, CodeAgents.app, ca-services stop)."
            );
            return;
        }
        const choice = await vscode.window.showWarningMessage(
            "Stop the CodeAgents backend? Running sessions in every window will be interrupted.",
            { modal: true },
            "Stop Backend"
        );
        if (choice !== "Stop Backend") {
            return;
        }
        try {
            if (process.platform === "win32") {
                spawn("taskkill", ["/pid", String(pid), "/T", "/F"], { stdio: "ignore" });
            } else {
                try {
                    process.kill(-pid, "SIGTERM"); // the whole detached process group
                } catch {
                    process.kill(pid, "SIGTERM");
                }
            }
        } catch (err) {
            void vscode.window.showErrorMessage(`CodeAgents: could not stop pid ${pid}: ${String(err)}`);
            return;
        }
        await this.context.globalState.update(OWNED_KEY, undefined);
        await this.updateOwnedContext();
        setTimeout(() => void this.monitor.check(), 1_000);
        vscode.window.setStatusBarMessage("CodeAgents backend stopped", 4000);
    }

    /** Ask once where CodeAgents lives; stores user (global) settings. */
    async configure(): Promise<boolean> {
        type Item = vscode.QuickPickItem & { id: "repo" | "exe" | "cmd" | "settings" };
        const items: Item[] = [
            {
                id: "repo",
                label: "$(folder) Select CodeAgents repository folder…",
                detail: "Uses <repo>/.venv/bin/codeagents serve … --gui-dir <repo>/gui/dist",
            },
            { id: "exe", label: "$(file-binary) Select the codeagents executable…" },
            { id: "cmd", label: "$(terminal) Enter a custom start command…" },
            { id: "settings", label: "$(settings-gear) Open CodeAgents settings" },
        ];
        const pick = await vscode.window.showQuickPick(items, {
            title: "Where is CodeAgents installed?",
            placeHolder: "The choice is saved in your user settings",
        });
        if (!pick) {
            return false;
        }
        const config = vscode.workspace.getConfiguration("codeagents");
        const target = vscode.ConfigurationTarget.Global;
        switch (pick.id) {
            case "repo": {
                const uris = await vscode.window.showOpenDialog({
                    canSelectFolders: true,
                    canSelectFiles: false,
                    canSelectMany: false,
                    openLabel: "Use this CodeAgents repository",
                    defaultUri: vscode.Uri.file(os.homedir()),
                });
                const repo = uris?.[0]?.fsPath;
                if (!repo) {
                    return false;
                }
                if (!fs.existsSync(path.join(repo, "pyproject.toml")) && !fs.existsSync(path.join(repo, ".venv"))) {
                    const go = await vscode.window.showWarningMessage(
                        `${repo} does not look like a CodeAgents checkout (no pyproject.toml or .venv). Use it anyway?`,
                        "Use Anyway"
                    );
                    if (go !== "Use Anyway") {
                        return false;
                    }
                }
                await config.update("repoPath", repo, target);
                await config.update("backendCommand", undefined, target);
                return true;
            }
            case "exe": {
                const uris = await vscode.window.showOpenDialog({
                    canSelectFiles: true,
                    canSelectFolders: false,
                    canSelectMany: false,
                    openLabel: "Use this executable",
                });
                const exe = uris?.[0]?.fsPath;
                if (!exe) {
                    return false;
                }
                const repo = inferRepoFromExecutable(exe, process.platform);
                if (repo) {
                    await config.update("repoPath", repo, target);
                    await config.update("backendCommand", undefined, target);
                } else {
                    await config.update(
                        "backendCommand",
                        `"${exe}" serve --host \${host} --port \${port} --workspace "\${workspaceFolder}"`,
                        target
                    );
                    void vscode.window.showInformationMessage(
                        "CodeAgents: saved codeagents.backendCommand. Add `--gui-dir <path to gui/dist>` to it so session panels can load the GUI."
                    );
                }
                return true;
            }
            case "cmd": {
                const settings = readSettings();
                const { port } = hostAndPort(settings.serverUrl);
                const value = await vscode.window.showInputBox({
                    title: "Command that starts the CodeAgents backend",
                    prompt: "Runs in a shell with cwd = workspace folder. Variables: ${host} ${port} ${workspaceFolder} ${repoPath}",
                    value:
                        settings.backendCommand ||
                        `codeagents serve --host \${host} --port \${port} --workspace "\${workspaceFolder}" --gui-dir /path/to/CodeAgents/gui/dist`,
                    placeHolder: `codeagents serve --port ${port}`,
                    ignoreFocusOut: true,
                });
                if (!value?.trim()) {
                    return false;
                }
                await config.update("backendCommand", value.trim(), target);
                return true;
            }
            case "settings":
                await vscode.commands.executeCommand("workbench.action.openSettings", "codeagents");
                return false;
        }
    }

    private ensureTail(): void {
        if (!this.tail && fs.existsSync(this.logFile)) {
            let offset = 0;
            try {
                const size = fs.statSync(this.logFile).size;
                offset = Math.max(0, size - 64 * 1024);
            } catch {
                /* ignore */
            }
            this.tail = new LogTail(this.logFile, this.backendOutput, offset);
        }
    }
}

/** Folder for the backend's cwd/--workspace: active editor's folder, else the first one. */
export function pickWorkspaceFolder(): string {
    const active = vscode.window.activeTextEditor?.document.uri;
    const folder =
        (active && vscode.workspace.getWorkspaceFolder(active)) ??
        vscode.workspace.workspaceFolders?.find((f) => f.uri.scheme === "file");
    return folder?.uri.fsPath ?? os.homedir();
}
