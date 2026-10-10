import assert from "node:assert/strict";
import * as http from "node:http";
import type { AddressInfo } from "node:net";
import { test } from "node:test";
import { buildGenerateRequest, classifyFailure } from "../completion";
import { ollamaGenerate } from "../ollama";

type Handler = (req: http.IncomingMessage, body: string, res: http.ServerResponse) => void;

/** A loopback fake of Ollama; the handler sees the parsed request. */
async function withServer(handler: Handler, fn: (baseUrl: string) => Promise<void>): Promise<void> {
    const server = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => handler(req, Buffer.concat(chunks).toString("utf8"), res));
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const { port } = server.address() as AddressInfo;
    try {
        await fn(`http://127.0.0.1:${port}/`);
    } finally {
        server.closeAllConnections();
        await new Promise<void>((resolve) => server.close(() => resolve()));
    }
}

const BODY = buildGenerateRequest({ prefix: "def f():\n    ", suffix: "\n", singleLine: false }, { model: "m", maxTokens: 16 });

test("ollamaGenerate posts the FIM body to /api/generate", async () => {
    let seen: { method?: string; url?: string; type?: string; body?: unknown } = {};
    await withServer(
        (req, body, res) => {
            seen = { method: req.method, url: req.url, type: req.headers["content-type"], body: JSON.parse(body) };
            res.writeHead(200, { "Content-Type": "application/json" });
            res.end(JSON.stringify({ model: "m", response: "return 1", done: true, done_reason: "length" }));
        },
        async (base) => {
            const result = await ollamaGenerate(base, BODY);
            assert.deepEqual(result, { response: "return 1", doneReason: "length" });
        }
    );
    assert.equal(seen.method, "POST");
    assert.equal(seen.url, "/api/generate");
    assert.equal(seen.type, "application/json");
    assert.deepEqual(seen.body, BODY);
});

test("ollamaGenerate: a missing model is a 404 classified as model-missing", async () => {
    await withServer(
        (_req, _body, res) => {
            res.writeHead(404, { "Content-Type": "application/json" });
            res.end(JSON.stringify({ error: 'model "m" not found, try pulling it first' }));
        },
        async (base) => {
            const err = await ollamaGenerate(base, BODY).then(
                () => assert.fail("should reject"),
                (e: unknown) => e as Error & { status: number }
            );
            assert.equal(err.status, 404);
            assert.match(err.message, /not found/);
            assert.equal(classifyFailure(err), "model-missing");
        }
    );
});

test("ollamaGenerate: a stopped server is unreachable", async () => {
    let base = "";
    await withServer(
        () => undefined,
        async (b) => {
            base = b;
        }
    );
    const err = await ollamaGenerate(base, BODY).then(
        () => assert.fail("should reject"),
        (e: unknown) => e as Error
    );
    assert.equal(classifyFailure(err), "unreachable");
    assert.match(err.message, /not reachable/);
});

test("ollamaGenerate: aborting cancels the request and closes the connection", async () => {
    let closed!: Promise<void>;
    await withServer(
        (req) => {
            // Never answer; resolve once the client goes away.
            closed = new Promise((resolve) => req.socket.once("close", () => resolve()));
        },
        async (base) => {
            const controller = new AbortController();
            const pending = ollamaGenerate(base, BODY, { signal: controller.signal });
            await new Promise((r) => setTimeout(r, 30));
            controller.abort();
            const err = await pending.then(
                () => assert.fail("should reject"),
                (e: unknown) => e as Error
            );
            assert.equal(classifyFailure(err), "cancelled");
            await closed;
        }
    );
});

test("ollamaGenerate: a slow answer times out", async () => {
    await withServer(
        () => undefined,
        async (base) => {
            const err = await ollamaGenerate(base, BODY, { timeoutMs: 50 }).then(
                () => assert.fail("should reject"),
                (e: unknown) => e as Error
            );
            assert.equal(classifyFailure(err), "timeout");
        }
    );
});

test("ollamaGenerate: a 200 without `response` is an error", async () => {
    await withServer(
        (_req, _body, res) => {
            res.writeHead(200, { "Content-Type": "application/json" });
            res.end("{}");
        },
        async (base) => {
            const err = await ollamaGenerate(base, BODY).then(
                () => assert.fail("should reject"),
                (e: unknown) => e as Error
            );
            assert.equal(classifyFailure(err), "error");
        }
    );
});
