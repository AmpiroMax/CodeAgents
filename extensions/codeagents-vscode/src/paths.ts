/**
 * Path helpers for messages coming from the embedded GUI (`openFile`) and for
 * formatting editor locations in outgoing messages. Pure: no vscode.
 */
import * as os from "os";
import * as path from "path";

type PathApi = Pick<path.PlatformPath, "isAbsolute" | "resolve" | "relative" | "normalize" | "sep">;

export interface PathOptions {
    /** Home directory used to expand `~` (defaults to os.homedir()). */
    home?: string;
    /** `path.posix` / `path.win32` for tests; defaults to the host's `path`. */
    pathApi?: PathApi;
}

export interface FileLocation {
    /** Absolute, normalised file system path. */
    path: string;
    /** 1-based line, if known. */
    line?: number;
    /** 1-based column, if known. */
    column?: number;
}

function positiveInt(v: unknown): number | undefined {
    const n = typeof v === "string" && v.trim() !== "" ? Number(v) : v;
    return typeof n === "number" && Number.isFinite(n) && n >= 1 ? Math.floor(n) : undefined;
}

/**
 * Split a trailing location suffix off a path:
 * `a.ts:12`, `a.ts:12:4`, `a.ts#L12`, `a.ts#L12-L20`, `a.ts(12,4)`.
 * Windows drive letters (`C:\x`) are left alone because the suffix must be digits.
 */
export function splitLineSuffix(raw: string): { path: string; line?: number; column?: number } {
    let m = /^(.*?)#L(\d+)(?:C(\d+))?(?:-L?\d+)?$/.exec(raw);
    if (!m) {
        m = /^(.+?):(\d+)(?::(\d+))?$/.exec(raw);
    }
    if (!m) {
        m = /^(.+?)\((\d+)(?:,\s*(\d+))?\)$/.exec(raw);
    }
    if (!m || !m[1]) {
        return { path: raw };
    }
    const line = positiveInt(m[2]);
    const column = positiveInt(m[3]);
    return {
        path: m[1],
        ...(line !== undefined ? { line } : {}),
        ...(column !== undefined ? { column } : {}),
    };
}

/** Strip a `file://` scheme and expand `~`. Returns the path unchanged otherwise. */
export function normalizeRawPath(raw: string, opts: PathOptions = {}): string {
    let p = raw.trim();
    if (/^file:\/\//i.test(p)) {
        try {
            const u = new URL(p);
            p = decodeURIComponent(u.pathname);
            // file:///C:/x → /C:/x on Windows-style paths
            if (/^\/[A-Za-z]:[\\/]/.test(p)) {
                p = p.slice(1);
            }
        } catch {
            p = p.replace(/^file:\/\//i, "");
        }
    }
    if (p === "~" || p.startsWith("~/") || p.startsWith("~\\")) {
        p = (opts.home ?? os.homedir()) + p.slice(1);
    }
    return p;
}

/**
 * Resolve a path the GUI/agent mentioned to an absolute path. Relative paths
 * are taken relative to the project root. Returns undefined for a relative
 * path when no root is known, or for an empty input.
 */
export function resolveFilePath(raw: string, root: string | undefined, opts: PathOptions = {}): string | undefined {
    const api = opts.pathApi ?? path;
    const p = normalizeRawPath(raw, opts);
    if (!p) {
        return undefined;
    }
    if (api.isAbsolute(p)) {
        return api.normalize(p);
    }
    if (!root) {
        return undefined;
    }
    return api.resolve(root, p);
}

/**
 * Turn an `openFile` message (`{path, line?, column?}`) into a location.
 * An explicit `line` wins over a `:12` suffix in the path.
 */
export function resolveOpenFileRequest(
    msg: { path?: unknown; line?: unknown; column?: unknown },
    root: string | undefined,
    opts: PathOptions = {}
): FileLocation | undefined {
    if (typeof msg.path !== "string" || msg.path.trim() === "") {
        return undefined;
    }
    let rawPath = msg.path.trim();
    let line = positiveInt(msg.line);
    let column = positiveInt(msg.column);
    if (line === undefined) {
        const split = splitLineSuffix(rawPath);
        rawPath = split.path;
        line = split.line;
        column = column ?? split.column;
    }
    const abs = resolveFilePath(rawPath, root, opts);
    if (!abs) {
        return undefined;
    }
    return {
        path: abs,
        ...(line !== undefined ? { line } : {}),
        ...(column !== undefined ? { column } : {}),
    };
}

/** True when `child` is `parent` or inside it. */
export function isInside(child: string, parent: string, pathApi: PathApi = path): boolean {
    const rel = pathApi.relative(parent, child);
    return rel === "" || (!rel.startsWith("..") && !pathApi.isAbsolute(rel));
}

/**
 * Project-relative display path with forward slashes, or the absolute path
 * if the file is outside the root.
 */
export function displayPath(absPath: string, root: string | undefined, pathApi: PathApi = path): string {
    if (root && isInside(absPath, root, pathApi)) {
        const rel = pathApi.relative(root, absPath);
        return rel === "" ? "." : rel.split(pathApi.sep).join("/");
    }
    return absPath;
}
