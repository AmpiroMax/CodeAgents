/**
 * Inline completion (fill-in-the-middle) logic: the prefix/suffix window
 * around the cursor, the Ollama `/api/generate` request body, clean-up of the
 * model's output and the back-off policy after failures. Pure: no vscode.
 */

export const DEFAULT_COMPLETION_MODEL = "qwen2.5-coder:1.5b-base";
export const DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434";

/** Hard caps on the window, on top of the line counts (long lines, minified files). */
export const MAX_PREFIX_CHARS = 12_000;
export const MAX_SUFFIX_CHARS = 4_000;
/** Bigger documents get no completions at all. */
export const MAX_DOCUMENT_CHARS = 1_000_000;
/** Fixed so Ollama never reloads the model over a changed context size. Fits both caps (~4.5k tokens) plus the output. */
export const COMPLETION_NUM_CTX = 8192;
export const COMPLETION_KEEP_ALIVE = "30m";

export interface CompletionSettings {
    enabled: boolean;
    model: string;
    ollamaUrl: string;
    /** `num_predict`. */
    maxTokens: number;
    debounceMs: number;
    prefixLines: number;
    suffixLines: number;
}

export const DEFAULT_COMPLETION_SETTINGS: CompletionSettings = {
    enabled: true,
    model: DEFAULT_COMPLETION_MODEL,
    ollamaUrl: DEFAULT_OLLAMA_URL,
    maxTokens: 128,
    debounceMs: 250,
    prefixLines: 300,
    suffixLines: 100,
};

function clampInt(v: unknown, min: number, max: number, fallback: number): number {
    const n = typeof v === "number" ? v : typeof v === "string" && v.trim() !== "" ? Number(v) : NaN;
    return Number.isFinite(n) ? Math.min(max, Math.max(min, Math.floor(n))) : fallback;
}

function nonEmpty(v: unknown, fallback: string): string {
    return typeof v === "string" && v.trim() !== "" ? v.trim() : fallback;
}

/** Raw configuration values → settings with defaults and sane bounds. */
export function normalizeCompletionSettings(raw: { [K in keyof CompletionSettings]?: unknown }): CompletionSettings {
    const d = DEFAULT_COMPLETION_SETTINGS;
    return {
        enabled: typeof raw.enabled === "boolean" ? raw.enabled : d.enabled,
        model: nonEmpty(raw.model, d.model),
        ollamaUrl: nonEmpty(raw.ollamaUrl, d.ollamaUrl).replace(/\/+$/, ""),
        maxTokens: clampInt(raw.maxTokens, 1, 2048, d.maxTokens),
        debounceMs: clampInt(raw.debounceMs, 0, 5000, d.debounceMs),
        prefixLines: clampInt(raw.prefixLines, 0, 5000, d.prefixLines),
        suffixLines: clampInt(raw.suffixLines, 0, 5000, d.suffixLines),
    };
}

/** True when the document is too big to complete in (checked on every keystroke, so cheap inputs only). */
export function isDocumentTooLarge(chars: number, max: number = MAX_DOCUMENT_CHARS): boolean {
    return chars > max;
}

// ── window ──────────────────────────────────────────────────────────────

/** The document seen line by line (no EOL characters), like `vscode.TextDocument`. */
export interface TextLines {
    readonly lineCount: number;
    lineText(line: number): string;
}

export interface WindowOptions {
    prefixLines: number;
    suffixLines: number;
    maxPrefixChars?: number;
    maxSuffixChars?: number;
}

export interface CompletionWindow {
    /** Text before the cursor, `\n`-joined; ends with `linePrefix`. */
    prefix: string;
    /** Text after the cursor, `\n`-joined; starts with `lineSuffix`. */
    suffix: string;
    /** The cursor's line, before / after the cursor. */
    linePrefix: string;
    lineSuffix: string;
    /** First document line (0-based) in `prefix`. */
    startLine: number;
    /** Code follows the cursor on its line: complete that line only. */
    singleLine: boolean;
}

/**
 * Granularity of the window's first line. Snapping it keeps the prompt's
 * start identical while the user types nearby, so Ollama can reuse its KV
 * cache instead of re-reading the whole prefix on every request.
 */
export function windowAlignment(prefixLines: number): number {
    return Math.max(1, Math.min(32, Math.floor(prefixLines / 8)));
}

/**
 * Prefix = up to `prefixLines` whole lines above the cursor plus the line up
 * to the cursor; suffix = the rest of the line plus up to `suffixLines` lines
 * below. Both are capped by characters: the prefix loses lines from the top,
 * the suffix from the bottom.
 */
export function buildCompletionWindow(
    doc: TextLines,
    line: number,
    character: number,
    opts: WindowOptions
): CompletionWindow {
    const maxPrefix = Math.max(0, opts.maxPrefixChars ?? MAX_PREFIX_CHARS);
    const maxSuffix = Math.max(0, opts.maxSuffixChars ?? MAX_SUFFIX_CHARS);
    const current = doc.lineText(line);
    const linePrefix = current.slice(0, character);
    const lineSuffix = current.slice(character);

    const align = windowAlignment(opts.prefixLines);
    let start = Math.max(0, line - Math.max(0, opts.prefixLines));
    if (start > 0) {
        start = Math.min(line, Math.ceil(start / align) * align);
    }
    // Walk up from the cursor while whole lines fit the character cap.
    const above: string[] = [];
    let size = linePrefix.length;
    let fit = line;
    while (fit > start) {
        const text = doc.lineText(fit - 1);
        if (size + text.length + 1 > maxPrefix) {
            break;
        }
        size += text.length + 1;
        above.push(text);
        fit--;
    }
    above.reverse();
    let first = fit;
    if (fit > start) {
        // Cut by the cap: snap to an aligned line as well, unless that loses more than half of what fits.
        const aligned = Math.ceil(fit / align) * align;
        if ((line - aligned) * 2 >= line - fit) {
            first = aligned;
        }
    }
    let prefix = above.slice(first - fit).map((l) => l + "\n").join("") + linePrefix;
    if (prefix.length > maxPrefix) {
        prefix = prefix.slice(prefix.length - maxPrefix);
    }

    let suffix = lineSuffix.length > maxSuffix ? lineSuffix.slice(0, maxSuffix) : lineSuffix;
    const last = Math.min(doc.lineCount - 1, line + Math.max(0, opts.suffixLines));
    for (let i = line + 1; i <= last; i++) {
        const text = doc.lineText(i);
        if (suffix.length + 1 + text.length > maxSuffix) {
            break;
        }
        suffix += "\n" + text;
    }

    return {
        prefix,
        suffix,
        linePrefix,
        lineSuffix,
        startLine: first,
        singleLine: /\S/.test(lineSuffix),
    };
}

// ── request ─────────────────────────────────────────────────────────────

/**
 * Special tokens of common FIM models (Qwen2.5-Coder, StarCoder, CodeLlama).
 * `options.stop` replaces the Modelfile's stop list, so it has to repeat them.
 */
export const FIM_STOP_TOKENS: readonly string[] = [
    "<|endoftext|>",
    "<|fim_prefix|>",
    "<|fim_suffix|>",
    "<|fim_middle|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<|im_start|>",
    "<|im_end|>",
    "<EOT>",
];

/** Mid-line: stop at the end of the line. Otherwise stop at two blank lines (end of a block). */
export function stopSequences(singleLine: boolean): string[] {
    return [...FIM_STOP_TOKENS, singleLine ? "\n" : "\n\n\n"];
}

/** Body of Ollama's `POST /api/generate`. */
export interface GenerateRequest {
    model: string;
    prompt: string;
    suffix: string;
    stream: false;
    keep_alive: string;
    options: {
        num_predict: number;
        num_ctx: number;
        temperature: number;
        top_p: number;
        stop: string[];
    };
}

/**
 * Fill-in-the-middle request: `prompt` is the text before the cursor and
 * `suffix` the text after it. With a suffix, Ollama applies the model's FIM
 * template itself, so `raw` is not needed.
 */
export function buildGenerateRequest(
    window: Pick<CompletionWindow, "prefix" | "suffix" | "singleLine">,
    opts: { model: string; maxTokens: number }
): GenerateRequest {
    return {
        model: opts.model,
        prompt: window.prefix,
        suffix: window.suffix,
        stream: false,
        keep_alive: COMPLETION_KEEP_ALIVE,
        options: {
            num_predict: opts.maxTokens,
            num_ctx: COMPLETION_NUM_CTX,
            temperature: 0.2,
            top_p: 0.9,
            stop: stopSequences(window.singleLine),
        },
    };
}

// ── post-processing ─────────────────────────────────────────────────────

export interface PostProcessContext {
    linePrefix: string;
    lineSuffix: string;
    suffix: string;
    singleLine: boolean;
    /** Ollama stopped at `num_predict` (`done_reason: "length"`). */
    truncated?: boolean;
    stop?: readonly string[];
}

/** Cut `text` at the earliest stop sequence. */
export function cutAtStop(text: string, stops: readonly string[]): string {
    let end = text.length;
    for (const s of stops) {
        if (!s) {
            continue;
        }
        const i = text.indexOf(s);
        if (i >= 0 && i < end) {
            end = i;
        }
    }
    return text.slice(0, end);
}

/** First non-blank line below the cursor's line, if any. */
function nextCodeLine(suffix: string): string | undefined {
    return suffix
        .split("\n")
        .slice(1)
        .find((l) => l.trim() !== "");
}

/**
 * Models often finish the gap and then keep going, re-typing the code that
 * already follows the cursor. Cut before the first completion line equal
 * (indentation included) to the next non-blank line of the suffix.
 */
function cutAtSuffixRepeat(text: string, ctx: PostProcessContext): string {
    const anchor = nextCodeLine(ctx.suffix)?.trimEnd();
    if (!anchor) {
        return text;
    }
    const lines = text.split("\n");
    for (let i = 0; i < lines.length; i++) {
        const line = lines[i] ?? "";
        if (line.trim() === "") {
            continue;
        }
        // Line 0 continues the cursor's line.
        const full = (i === 0 ? ctx.linePrefix + line : line).trimEnd();
        if (full === anchor) {
            return lines.slice(0, i).join("\n");
        }
    }
    return text;
}

/**
 * Turn the raw model output into the text to insert at the cursor. Returns
 * "" when there is nothing useful to show.
 */
export function postProcessCompletion(raw: string, ctx: PostProcessContext): string {
    let text = raw.replace(/\r\n?/g, "\n");
    text = cutAtStop(text, ctx.stop ?? FIM_STOP_TOKENS);
    if (ctx.singleLine) {
        const nl = text.indexOf("\n");
        if (nl >= 0) {
            text = text.slice(0, nl);
        }
    } else if (ctx.truncated && text.includes("\n")) {
        // Ran out of tokens: the last line is most likely cut mid-statement.
        text = text.slice(0, text.lastIndexOf("\n"));
    }
    text = cutAtSuffixRepeat(text, ctx);
    if (ctx.singleLine) {
        // The model re-typed the rest of the line (`a, b)` before an existing `)`).
        // Only for 2+ characters: a single `)` may well be a needed extra bracket.
        const rest = ctx.lineSuffix.trim();
        const body = text.trimEnd();
        if (rest.length >= 2 && body.endsWith(rest)) {
            text = body.slice(0, body.length - rest.length);
        }
    }
    text = text.trimEnd();
    const core = text.trim();
    if (!core) {
        return "";
    }
    // Nothing new: the completion is just the text that already follows the cursor.
    if (ctx.suffix.trimStart().startsWith(core)) {
        return "";
    }
    return text;
}

// ── failures and back-off ───────────────────────────────────────────────

export type FailureKind = "cancelled" | "unreachable" | "model-missing" | "unsupported" | "timeout" | "error";

/** The shape of errors from ollama.ts (`ApiError`, abort and socket errors). */
export interface FailureInfo {
    name?: string;
    message?: string;
    /** HTTP status; 0 for network-level failures. */
    status?: number;
    code?: string;
    body?: unknown;
}

const UNREACHABLE_CODES = new Set([
    "ECONNREFUSED",
    "ENOTFOUND",
    "EHOSTUNREACH",
    "ENETUNREACH",
    "ECONNRESET",
    "EAI_AGAIN",
    "EADDRNOTAVAIL",
    "EPIPE",
]);

function failureText(err: FailureInfo): string {
    const b = err.body;
    if (typeof b === "object" && b !== null && typeof (b as { error?: unknown }).error === "string") {
        return (b as { error: string }).error;
    }
    return typeof b === "string" ? b : err.message ?? "";
}

export function classifyFailure(err: FailureInfo): FailureKind {
    if (err.name === "AbortError" || err.code === "ABORT_ERR") {
        return "cancelled";
    }
    if (err.code === "ETIMEDOUT") {
        return "timeout";
    }
    if ((err.code !== undefined && UNREACHABLE_CODES.has(err.code)) || err.status === 0) {
        return "unreachable";
    }
    if (!err.status) {
        return "error";
    }
    const text = failureText(err);
    // Ollama: 404 {"error":"model \"x\" not found, try pulling it first"}
    if (err.status === 404 && /model/i.test(text)) {
        return "model-missing";
    }
    // Ollama: 400 {"error":"… does not support insert"} for models without a FIM template,
    // "… does not support generate" for embedding models.
    if (err.status === 400 && /does not support (insert|generate|suffix|fim)/i.test(text)) {
        return "unsupported";
    }
    return "error";
}

/** How long completions pause after each kind of failure. */
export const BACKOFF_MS: Record<Exclude<FailureKind, "cancelled">, number> = {
    unreachable: 30_000,
    "model-missing": 60_000,
    unsupported: 300_000,
    timeout: 10_000,
    error: 5_000,
};

/**
 * Pauses completions after failures so a stopped Ollama or a missing model
 * costs one request per pause, not one per keystroke. Warnings that need the
 * user (missing model, model without FIM) are shown once per session and
 * model; log lines only when the kind of failure changes.
 */
export class CompletionBackoff {
    private until = 0;
    private lastKind: FailureKind | undefined;
    private readonly warned = new Set<string>();

    constructor(private readonly now: () => number = Date.now) {}

    get blocked(): boolean {
        return this.now() < this.until;
    }

    /** Milliseconds left in the current pause. */
    get remainingMs(): number {
        return Math.max(0, this.until - this.now());
    }

    fail(kind: FailureKind, model: string): { warn: boolean; log: boolean; pauseMs: number } {
        if (kind === "cancelled") {
            return { warn: false, log: false, pauseMs: 0 };
        }
        const pauseMs = BACKOFF_MS[kind];
        this.until = this.now() + pauseMs;
        const log = kind !== this.lastKind;
        this.lastKind = kind;
        let warn = false;
        if (kind === "model-missing" || kind === "unsupported") {
            const key = `${kind}\u0000${model}`;
            warn = !this.warned.has(key);
            this.warned.add(key);
        }
        return { warn, log, pauseMs };
    }

    /** Returns true when this success ends a failure streak. */
    succeed(): boolean {
        const recovered = this.lastKind !== undefined;
        this.until = 0;
        this.lastKind = undefined;
        return recovered;
    }

    /** Settings changed or the user asked explicitly: retry now (warnings stay once per session). */
    reset(): void {
        this.until = 0;
        this.lastKind = undefined;
    }
}

/** Shell command to install a model (quoted only when needed). */
export function pullCommand(model: string): string {
    return /^[\w.:/@-]+$/.test(model) ? `ollama pull ${model}` : `ollama pull '${model.replace(/'/g, "'\\''")}'`;
}
