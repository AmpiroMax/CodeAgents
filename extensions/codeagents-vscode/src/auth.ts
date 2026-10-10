/**
 * API token for the CodeAgents backend (src/codeagents/surfaces/http/auth.py).
 *
 * `codeagents serve` writes a random token to `~/.codeagents/api_token` (mode
 * 0600) and wants it on every endpoint except `/health` and `/ui/`. We read
 * the same sources as the server: `CODEAGENTS_API_TOKEN`, else the file at
 * `CODEAGENTS_API_TOKEN_FILE` or `~/.codeagents/api_token`. The file is
 * re-read when it changes (the backend may create it after we start).
 * No vscode imports: runs under plain node too.
 */
import * as fs from "fs";
import * as os from "os";
import * as path from "path";

/** `process.env`-like: reads CODEAGENTS_API_TOKEN and CODEAGENTS_API_TOKEN_FILE. */
export type TokenEnv = Record<string, string | undefined>;

export function tokenFilePath(env: TokenEnv = process.env, home: string = os.homedir()): string {
    const raw = (env.CODEAGENTS_API_TOKEN_FILE ?? "").trim();
    if (raw) {
        return raw.startsWith("~") ? path.join(home, raw.slice(1)) : raw;
    }
    return path.join(home, ".codeagents", "api_token");
}

let cache: { file: string; mtimeMs: number; token: string | undefined } | undefined;

/** The token, or undefined when none is configured (the server may not need one). */
export function readApiToken(env: TokenEnv = process.env, home: string = os.homedir()): string | undefined {
    const explicit = (env.CODEAGENTS_API_TOKEN ?? "").trim();
    if (explicit) {
        return explicit;
    }
    const file = tokenFilePath(env, home);
    let mtimeMs: number;
    try {
        mtimeMs = fs.statSync(file).mtimeMs;
    } catch {
        cache = undefined;
        return undefined;
    }
    if (cache && cache.file === file && cache.mtimeMs === mtimeMs) {
        return cache.token;
    }
    let token: string | undefined;
    try {
        token = fs.readFileSync(file, "utf8").trim() || undefined;
    } catch {
        token = undefined;
    }
    cache = { file, mtimeMs, token };
    return token;
}

/** `{Authorization: "Bearer …"}` when a token is known, else `{}`. */
export function authHeaders(token: string | undefined): Record<string, string> {
    return token ? { Authorization: `Bearer ${token}` } : {};
}
