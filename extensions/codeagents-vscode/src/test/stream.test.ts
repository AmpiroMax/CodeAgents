import assert from "node:assert/strict";
import { test } from "node:test";
import { ApiError, SessionStreamEvent, StreamEnd, StreamHandle, StreamHandlers } from "../api";
import { backoffDelay, SessionsStream, StreamState, Timers } from "../stream";

test("backoffDelay grows exponentially and is capped", () => {
    const mid = () => 0.5; // no jitter
    assert.deepEqual(
        [0, 1, 2, 3, 4, 5, 6, 10, 100].map((a) => backoffDelay(a, 1000, 30_000, mid)),
        [1000, 2000, 4000, 8000, 16000, 30000, 30000, 30000, 30000]
    );
    assert.equal(backoffDelay(0, 1000, 30_000, () => 0), 800);
    assert.equal(backoffDelay(0, 1000, 30_000, () => 0.999999), 1200);
    assert.equal(backoffDelay(20, 1000, 30_000, () => 0.999999), 30_000);
});

class FakeTimers implements Timers {
    private seq = 0;
    queue = new Map<number, { fn: () => void; ms: number }>();
    setTimeout(fn: () => void, ms: number): unknown {
        const id = ++this.seq;
        this.queue.set(id, { fn, ms });
        return id;
    }
    clearTimeout(handle: unknown): void {
        this.queue.delete(handle as number);
    }
    /** Run the pending timer with the given delay (or the earliest one). */
    fire(ms?: number): number {
        for (const [id, t] of this.queue) {
            if (ms === undefined || t.ms === ms) {
                this.queue.delete(id);
                t.fn();
                return t.ms;
            }
        }
        throw new Error(`no timer with ${ms} ms; pending: ${[...this.queue.values()].map((t) => t.ms).join(",")}`);
    }
    delays(): number[] {
        return [...this.queue.values()].map((t) => t.ms);
    }
}

interface FakeConn {
    handlers: StreamHandlers<SessionStreamEvent>;
    end(e: StreamEnd): void;
    closed: boolean;
}

function harness() {
    const timers = new FakeTimers();
    const conns: FakeConn[] = [];
    const events: SessionStreamEvent[] = [];
    const states: StreamState[] = [];
    const stream = new SessionsStream({
        timers,
        random: () => 0.5,
        idleTimeoutMs: 45_000,
        unsupportedRetryMs: 60_000,
        onEvent: (e) => events.push(e),
        onStateChange: (s) => states.push(s),
        open: (handlers): StreamHandle => {
            let resolve!: (e: StreamEnd) => void;
            const ended = new Promise<StreamEnd>((r) => (resolve = r));
            const conn: FakeConn = {
                handlers,
                closed: false,
                end: (e) => resolve(e),
            };
            conns.push(conn);
            return {
                ended,
                close: () => {
                    conn.closed = true;
                    resolve({ reason: "closed" });
                },
            };
        },
    });
    return { timers, conns, events, states, stream };
}

const tick = () => new Promise((r) => setImmediate(r));

test("delivers events and reconnects with backoff after the server closes", async () => {
    const h = harness();
    h.stream.start();
    assert.equal(h.conns.length, 1);
    h.conns[0]?.handlers.onOpen?.();
    h.conns[0]?.handlers.onEvent({ type: "ping" });
    h.conns[0]?.handlers.onEvent({ type: "session_status", chat_id: "c", project_id: "p", status: "running" });
    assert.equal(h.events.length, 2);
    assert.equal(h.stream.state, "open");

    h.conns[0]?.end({ reason: "end" });
    await tick();
    assert.equal(h.stream.state, "waiting");
    assert.ok(h.timers.delays().includes(1000));
    h.timers.fire(1000);
    assert.equal(h.conns.length, 2);

    // Second failure without ever opening → longer delay.
    h.conns[1]?.end({ reason: "error", error: new Error("ECONNRESET") });
    await tick();
    assert.ok(h.timers.delays().includes(2000));
    h.timers.fire(2000);
    assert.equal(h.conns.length, 3);

    // A successful open resets the backoff.
    h.conns[2]?.handlers.onOpen?.();
    h.conns[2]?.end({ reason: "end" });
    await tick();
    assert.ok(h.timers.delays().includes(1000));
    h.stream.stop();
});

test("idle watchdog closes a silent stream and reconnects", async () => {
    const h = harness();
    h.stream.start();
    h.conns[0]?.handlers.onOpen?.();
    assert.deepEqual(h.timers.delays(), [45_000]);
    h.timers.fire(45_000);
    assert.equal(h.conns[0]?.closed, true);
    await tick();
    assert.equal(h.stream.state, "waiting");
    h.timers.fire(1000);
    assert.equal(h.conns.length, 2);
    h.stream.stop();
});

test("404 means the endpoint is not implemented: slow retry, 'unsupported' state", async () => {
    const h = harness();
    h.stream.start();
    h.conns[0]?.end({ reason: "error", error: new ApiError("not found", 404) });
    await tick();
    assert.equal(h.stream.state, "unsupported");
    assert.deepEqual(h.timers.delays(), [60_000]);
    // kick() reconnects immediately (e.g. backend restarted).
    h.stream.kick();
    assert.equal(h.conns.length, 2);
    assert.deepEqual(h.timers.delays(), []);
    h.stream.stop();
});

test("stop() prevents reconnects and ignores late events", async () => {
    const h = harness();
    h.stream.start();
    const first = h.conns[0];
    h.stream.stop();
    assert.equal(first?.closed, true);
    await tick();
    assert.equal(h.stream.state, "stopped");
    assert.deepEqual(h.timers.delays(), []);
    first?.handlers.onEvent({ type: "ping" });
    assert.equal(h.events.length, 0);
    assert.equal(h.conns.length, 1);
});
