/**
 * Minimal Ollama client for inline completions: one non-streaming
 * `POST /api/generate`, cancellable with an AbortSignal. Talks to Ollama
 * directly, not to the CodeAgents backend. No vscode imports.
 */
import * as http from "http";
import * as https from "https";
import { ApiError, joinUrl } from "./api";
import type { GenerateRequest } from "./completion";

export interface GenerateResult {
    response: string;
    /** "stop", "length" (hit `num_predict`), … */
    doneReason: string | undefined;
}

export interface GenerateOptions {
    /** Aborting rejects with an `AbortError` and closes the connection, which stops generation in Ollama. */
    signal?: AbortSignal;
    timeoutMs?: number;
}

function errorText(body: unknown, fallback: string): string {
    if (typeof body === "object" && body !== null) {
        const e = (body as { error?: unknown }).error;
        if (typeof e === "string" && e) {
            return e;
        }
    }
    if (typeof body === "string" && body.trim()) {
        return body.trim().slice(0, 300);
    }
    return fallback;
}

export function ollamaGenerate(baseUrl: string, body: GenerateRequest, opts: GenerateOptions = {}): Promise<GenerateResult> {
    const url = joinUrl(baseUrl, "/api/generate");
    const data = Buffer.from(JSON.stringify(body), "utf8");
    const timeoutMs = opts.timeoutMs ?? 20_000;
    return new Promise<GenerateResult>((resolve, reject) => {
        const transport = url.protocol === "https:" ? https : http;
        const req = transport.request(
            url,
            {
                method: "POST",
                headers: {
                    Accept: "application/json",
                    "Content-Type": "application/json",
                    "Content-Length": data.length,
                },
                ...(opts.signal ? { signal: opts.signal } : {}),
            },
            (res) => {
                const chunks: Buffer[] = [];
                res.on("data", (c: Buffer) => chunks.push(c));
                res.on("error", reject);
                res.on("end", () => {
                    const status = res.statusCode ?? 0;
                    const text = Buffer.concat(chunks).toString("utf8");
                    let parsed: unknown = text;
                    try {
                        parsed = text.trim() ? JSON.parse(text) : undefined;
                    } catch {
                        /* keep raw text */
                    }
                    if (status < 200 || status >= 300) {
                        reject(
                            new ApiError(
                                `Ollama ${url.pathname} → HTTP ${status}: ${errorText(parsed, http.STATUS_CODES[status] ?? "error")}`,
                                status,
                                parsed
                            )
                        );
                        return;
                    }
                    const obj = typeof parsed === "object" && parsed !== null ? (parsed as Record<string, unknown>) : {};
                    if (typeof obj.response !== "string") {
                        reject(new ApiError(`Ollama ${url.pathname}: unexpected response`, status, parsed));
                        return;
                    }
                    resolve({
                        response: obj.response,
                        doneReason: typeof obj.done_reason === "string" ? obj.done_reason : undefined,
                    });
                });
            }
        );
        req.setTimeout(timeoutMs, () => {
            req.destroy(Object.assign(new Error(`timed out after ${timeoutMs} ms`), { code: "ETIMEDOUT" }));
        });
        req.on("error", (err: NodeJS.ErrnoException) => {
            if (err.name === "AbortError") {
                reject(err);
                return;
            }
            const code = typeof err.code === "string" ? err.code : undefined;
            const msg =
                code === "ECONNREFUSED"
                    ? `Ollama is not reachable at ${url.origin}`
                    : `Request to ${url.origin}${url.pathname} failed: ${err.message}`;
            reject(new ApiError(msg, 0, undefined, code));
        });
        req.end(data);
    });
}
