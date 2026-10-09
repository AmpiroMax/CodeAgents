/**
 * Long-lived subscription to `GET /sessions/stream` with reconnect + backoff
 * and an idle watchdog (the server pings every 15 s). No vscode imports.
 */
import { ApiError, SessionStreamEvent, StreamHandle, StreamHandlers } from "./api";

/** Exponential backoff with ±20 % jitter, capped at `maxMs`. */
export function backoffDelay(
    attempt: number,
    baseMs = 1_000,
    maxMs = 30_000,
    random: () => number = Math.random
): number {
    const exp = Math.min(maxMs, baseMs * 2 ** Math.max(0, Math.min(attempt, 30)));
    return Math.min(maxMs, Math.round(exp * (0.8 + 0.4 * random())));
}

export type StreamState = "stopped" | "connecting" | "open" | "waiting" | "unsupported";

export interface Timers {
    setTimeout(fn: () => void, ms: number): unknown;
    clearTimeout(handle: unknown): void;
}

const realTimers: Timers = {
    setTimeout: (fn, ms) => setTimeout(fn, ms),
    clearTimeout: (h) => clearTimeout(h as NodeJS.Timeout),
};

export interface SessionsStreamOptions {
    open(handlers: StreamHandlers<SessionStreamEvent>): StreamHandle;
    onEvent(event: SessionStreamEvent): void;
    onStateChange?(state: StreamState, detail?: string): void;
    log?(message: string): void;
    /** Reconnect if nothing (not even a ping) arrives for this long. */
    idleTimeoutMs?: number;
    /** Retry interval when the server does not implement the endpoint. */
    unsupportedRetryMs?: number;
    timers?: Timers;
    random?: () => number;
}

export class SessionsStream {
    private handle: StreamHandle | undefined;
    private running = false;
    private attempt = 0;
    private retryTimer: unknown;
    private watchdog: unknown;
    private _state: StreamState = "stopped";
    private readonly timers: Timers;

    constructor(private readonly opts: SessionsStreamOptions) {
        this.timers = opts.timers ?? realTimers;
    }

    get state(): StreamState {
        return this._state;
    }

    start(): void {
        if (this.running) {
            return;
        }
        this.running = true;
        this.attempt = 0;
        this.connect();
    }

    stop(): void {
        this.running = false;
        this.clearRetry();
        this.clearWatchdog();
        const h = this.handle;
        this.handle = undefined;
        h?.close();
        this.setState("stopped");
    }

    restart(): void {
        this.stop();
        this.start();
    }

    /** Reconnect now (e.g. after the backend came back) instead of waiting. */
    kick(): void {
        if (!this.running) {
            this.start();
            return;
        }
        if (this._state === "waiting" || this._state === "unsupported") {
            this.clearRetry();
            this.attempt = 0;
            this.connect();
        }
    }

    private setState(state: StreamState, detail?: string): void {
        if (state !== this._state) {
            this._state = state;
            this.opts.onStateChange?.(state, detail);
        }
    }

    private connect(): void {
        this.clearRetry();
        this.setState("connecting");
        const handle = this.opts.open({
            onOpen: () => {
                if (this.handle !== handle) {
                    return;
                }
                this.attempt = 0;
                this.setState("open");
                this.armWatchdog();
            },
            onEvent: (ev) => {
                if (this.handle !== handle) {
                    return;
                }
                this.armWatchdog();
                this.opts.onEvent(ev);
            },
            onBadLine: (err) => this.opts.log?.(`sessions stream: bad line skipped (${err.error.message})`),
        });
        this.handle = handle;
        void handle.ended.then((end) => {
            if (this.handle !== handle) {
                return;
            }
            this.handle = undefined;
            this.clearWatchdog();
            if (!this.running) {
                return;
            }
            if (end.reason === "error" && end.error instanceof ApiError && (end.error.isNotFound || end.error.status === 405)) {
                const ms = this.opts.unsupportedRetryMs ?? 60_000;
                this.opts.log?.(`sessions stream not available (${end.error.message}); retrying in ${ms / 1000}s`);
                this.setState("unsupported", end.error.message);
                this.retryTimer = this.timers.setTimeout(() => this.connect(), ms);
                return;
            }
            const delay = backoffDelay(this.attempt++, 1_000, 30_000, this.opts.random);
            const why = end.reason === "error" ? end.error.message : `stream ${end.reason}`;
            this.opts.log?.(`sessions stream disconnected (${why}); reconnecting in ${delay} ms`);
            this.setState("waiting", why);
            this.retryTimer = this.timers.setTimeout(() => this.connect(), delay);
        });
    }

    private armWatchdog(): void {
        this.clearWatchdog();
        const ms = this.opts.idleTimeoutMs ?? 45_000;
        this.watchdog = this.timers.setTimeout(() => {
            this.opts.log?.(`sessions stream idle for ${ms / 1000}s; reconnecting`);
            // Closing resolves `ended` with "closed"; the handler above reconnects.
            const h = this.handle;
            if (h) {
                h.close();
            }
        }, ms);
    }

    private clearWatchdog(): void {
        if (this.watchdog !== undefined) {
            this.timers.clearTimeout(this.watchdog);
            this.watchdog = undefined;
        }
    }

    private clearRetry(): void {
        if (this.retryTimer !== undefined) {
            this.timers.clearTimeout(this.retryTimer);
            this.retryTimer = undefined;
        }
    }
}
