/**
 * Minimal Ollama client for inline completions: one non-streaming
 * `POST /api/generate`, cancellable with an AbortSignal. Talks to Ollama
 * directly, not to the CodeAgents backend. No vscode imports.
 */
import { ApiError, joinUrl, requestJson } from "./httpTransport";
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

export function ollamaGenerate(baseUrl: string, body: GenerateRequest, opts: GenerateOptions = {}): Promise<GenerateResult> {
    const url = joinUrl(baseUrl, "/api/generate");
    return requestJson(url, {
        method: "POST",
        payload: body,
        timeoutMs: opts.timeoutMs ?? 20_000,
        signal: opts.signal,
    }, "Ollama").then(({ status, body }) => {
        const obj = typeof body === "object" && body !== null ? (body as Record<string, unknown>) : {};
        if (typeof obj.response !== "string") {
            throw new ApiError(`Ollama ${url.pathname}: unexpected response`, status, body);
        }
        return {
            response: obj.response,
            doneReason: typeof obj.done_reason === "string" ? obj.done_reason : undefined,
        };
    });
}
