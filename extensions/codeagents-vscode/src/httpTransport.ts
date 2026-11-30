import * as http from "http";
import * as https from "https";

export class ApiError extends Error {
    constructor(
        message: string,
        /** HTTP status, or 0 for network-level failures. */
        readonly status: number,
        readonly body?: unknown,
        readonly code?: string
    ) {
        super(message);
        this.name = "ApiError";
    }

    get isBusy(): boolean {
        return this.status === 409;
    }

    get isNetwork(): boolean {
        return this.status === 0;
    }

    get isNotFound(): boolean {
        return this.status === 404;
    }
}

/** Join a base URL (possibly with a path prefix) and an API path + query. */
export function joinUrl(base: string, apiPath: string): URL {
    const b = base.trim().replace(/\/+$/, "") + "/";
    return new URL(apiPath.replace(/^\/+/, ""), b);
}

type HttpOptions = {
    method: string;
    accept?: string;
    headers?: http.OutgoingHttpHeaders;
    payload?: unknown;
    timeoutMs?: number;
    signal?: AbortSignal;
};

export function openHttp(
    url: URL,
    options: HttpOptions,
    onResponse: (res: http.IncomingMessage) => void,
    onError: (err: NodeJS.ErrnoException) => void
): http.ClientRequest {
    const { method, accept = "application/json", payload, timeoutMs, signal } = options;
    const headers: http.OutgoingHttpHeaders = { Accept: accept, ...options.headers };
    const data = payload === undefined ? undefined : Buffer.from(JSON.stringify(payload), "utf8");
    if (data) {
        headers["Content-Type"] = "application/json";
        headers["Content-Length"] = data.length;
    }

    const transport = url.protocol === "https:" ? https : http;
    const req = transport.request(url, { method, headers, signal }, onResponse);
    if (timeoutMs !== undefined) {
        req.setTimeout(timeoutMs, () => {
            req.destroy(Object.assign(new Error(`timed out after ${timeoutMs} ms`), { code: "ETIMEDOUT" }));
        });
    }
    req.on("error", onError);
    req.end(data);
    return req;
}

export function readResponse(
    res: http.IncomingMessage,
    onBody: (status: number, text: string) => void,
    onError: (err: Error) => void
): void {
    const chunks: Buffer[] = [];
    res.on("data", (chunk: Buffer) => chunks.push(chunk));
    res.on("end", () => onBody(res.statusCode ?? 0, Buffer.concat(chunks).toString("utf8")));
    res.on("error", onError);
}

type Service = "CodeAgents" | "Ollama";

export function networkError(err: NodeJS.ErrnoException, url: URL, service: Service): Error {
    if (service === "Ollama" && err.name === "AbortError") return err;
    const code = typeof err.code === "string" ? err.code : undefined;
    const name = service === "CodeAgents" ? "CodeAgents backend" : service;
    const msg = code === "ECONNREFUSED"
        ? `${name} is not reachable at ${url.origin}`
        : `Request to ${url.origin}${url.pathname} failed: ${err.message}`;
    return new ApiError(msg, 0, undefined, code);
}

export function parseResponse(text: string, keepBlank = false): unknown {
    if (!keepBlank && !text.trim()) return undefined;
    try {
        return JSON.parse(text);
    } catch {
        return text;
    }
}

export function responseError(
    label: string,
    url: URL,
    status: number,
    body: unknown,
    service: Service,
    fallback = http.STATUS_CODES[status] ?? "error"
): ApiError {
    let detail: unknown;
    if (typeof body === "object" && body !== null) {
        const fields = body as Record<string, unknown>;
        detail = service === "Ollama" ? fields.error : fields.error ?? fields.detail ?? fields.message;
    } else if (typeof body === "string") {
        detail = body.trim().slice(0, 300);
    }
    return new ApiError(
        `${label} ${url.pathname} → HTTP ${status}: ${typeof detail === "string" && detail ? detail : fallback}`,
        status,
        body
    );
}

export function requestJson(
    url: URL,
    options: HttpOptions,
    service: Service
): Promise<{ status: number; body: unknown }> {
    return new Promise((resolve, reject) => {
        openHttp(url, options, (res) => {
            readResponse(res, (status, text) => {
                const body = parseResponse(text);
                if (status < 200 || status >= 300) {
                    const label = service === "Ollama" ? service : options.method;
                    reject(responseError(label, url, status, body, service));
                } else {
                    resolve({ status, body });
                }
            }, (err) => reject(service === "CodeAgents" ? networkError(err, url, service) : err));
        }, (err) => reject(networkError(err, url, service)));
    });
}
