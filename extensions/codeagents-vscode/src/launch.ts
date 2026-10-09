/**
 * How "CodeAgents: Start Backend" builds the backend command line. Pure: the
 * file-system probe is injected so this is unit-testable.
 */
import * as path from "path";
import { isLoopbackHost } from "./embed";

export interface LaunchInputs {
    /** `codeagents.backendCommand` — full shell command, may be empty. */
    backendCommand: string;
    /** `codeagents.repoPath` — CodeAgents clone, may be empty. */
    repoPath: string;
    serverUrl: string;
    /** cwd and `--workspace` for the backend. */
    workspaceFolder: string;
    platform: NodeJS.Platform;
    exists(p: string): boolean;
}

export type LaunchSpec =
    | { kind: "shell"; command: string; display: string }
    | { kind: "exec"; file: string; args: string[]; display: string };

export type LaunchResult =
    | { ok: true; spec: LaunchSpec; warnings: string[] }
    | { ok: false; reason: "not-configured" | "venv-missing" | "remote-host"; message: string };

export function hostAndPort(serverUrl: string): { host: string; port: number } {
    const u = new URL(serverUrl);
    const host = u.hostname.replace(/^\[|\]$/g, "");
    const port = u.port ? Number(u.port) : u.protocol === "https:" ? 443 : 80;
    return { host, port };
}

/** Replace `${name}` for the given names only; unknown variables stay as-is. */
export function substituteVariables(template: string, vars: Record<string, string>): string {
    return template.replace(/\$\{([A-Za-z_][A-Za-z0-9_]*)\}/g, (whole, name: string) =>
        Object.prototype.hasOwnProperty.call(vars, name) ? (vars[name] as string) : whole
    );
}

function pathFor(platform: NodeJS.Platform): path.PlatformPath {
    return platform === "win32" ? path.win32 : path.posix;
}

export function venvExecutable(repoPath: string, platform: NodeJS.Platform): string {
    const p = pathFor(platform);
    return platform === "win32"
        ? p.join(repoPath, ".venv", "Scripts", "codeagents.exe")
        : p.join(repoPath, ".venv", "bin", "codeagents");
}

/** `<repo>/.venv/bin/codeagents` → `<repo>`; undefined for other layouts. */
export function inferRepoFromExecutable(exe: string, platform: NodeJS.Platform): string | undefined {
    const p = pathFor(platform);
    const binDir = p.dirname(exe);
    const venvDir = p.dirname(binDir);
    const bin = p.basename(binDir).toLowerCase();
    if (p.basename(venvDir) === ".venv" && (bin === "bin" || bin === "scripts")) {
        return p.dirname(venvDir);
    }
    return undefined;
}

/** Quote for display (and for POSIX shells). */
export function quoteArg(arg: string, platform: NodeJS.Platform): string {
    if (/^[A-Za-z0-9_@%+=:,./\\-]+$/.test(arg)) {
        return arg;
    }
    return platform === "win32" ? `"${arg.replace(/"/g, '""')}"` : `'${arg.replace(/'/g, "'\\''")}'`;
}

export function buildLaunchSpec(input: LaunchInputs): LaunchResult {
    const { host, port } = hostAndPort(input.serverUrl);
    const repo = input.repoPath.trim();
    const custom = input.backendCommand.trim();
    if (custom) {
        const command = substituteVariables(custom, {
            host,
            port: String(port),
            workspaceFolder: input.workspaceFolder,
            repoPath: repo,
        });
        return { ok: true, spec: { kind: "shell", command, display: command }, warnings: [] };
    }
    if (!isLoopbackHost(host)) {
        return {
            ok: false,
            reason: "remote-host",
            message: `codeagents.serverUrl points at ${host}, which is not this machine. Start the backend there, or set codeagents.backendCommand.`,
        };
    }
    if (!repo) {
        return {
            ok: false,
            reason: "not-configured",
            message: "Tell the extension where CodeAgents is installed (repository folder or command).",
        };
    }
    const file = venvExecutable(repo, input.platform);
    if (!input.exists(file)) {
        return {
            ok: false,
            reason: "venv-missing",
            message: `${file} was not found. Run scripts/install.sh in the CodeAgents repository first, or set codeagents.backendCommand.`,
        };
    }
    const args = ["serve", "--host", host, "--port", String(port), "--workspace", input.workspaceFolder];
    const warnings: string[] = [];
    const guiDir = pathFor(input.platform).join(repo, "gui", "dist");
    if (input.exists(pathFor(input.platform).join(guiDir, "index.html"))) {
        args.push("--gui-dir", guiDir);
    } else {
        warnings.push(
            `${guiDir} has no build — session panels need the GUI. Build it with: cd gui && npm install && npm run build`
        );
    }
    const display = [file, ...args].map((a) => quoteArg(a, input.platform)).join(" ");
    return { ok: true, spec: { kind: "exec", file, args, display }, warnings };
}

/** NO_PROXY with loopback hosts added (keeps existing entries). */
export function mergeNoProxy(existing: string | undefined): string {
    const items = (existing ?? "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
    for (const h of ["localhost", "127.0.0.1", "::1"]) {
        if (!items.includes(h)) {
            items.push(h);
        }
    }
    return items.join(",");
}
