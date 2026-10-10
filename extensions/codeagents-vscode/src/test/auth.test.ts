import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as http from "node:http";
import * as os from "node:os";
import * as path from "node:path";
import { test } from "node:test";
import { CodeAgentsClient } from "../api";
import { authHeaders, readApiToken, tokenFilePath } from "../auth";

test("token path follows CODEAGENTS_API_TOKEN_FILE, defaulting to ~/.codeagents/api_token", () => {
    assert.equal(tokenFilePath({}, "/home/u"), path.join("/home/u", ".codeagents", "api_token"));
    assert.equal(tokenFilePath({ CODEAGENTS_API_TOKEN_FILE: "/etc/t" }, "/home/u"), "/etc/t");
    assert.equal(tokenFilePath({ CODEAGENTS_API_TOKEN_FILE: "~/t" }, "/home/u"), path.join("/home/u", "t"));
});

test("readApiToken: env wins, then the file (re-read when it changes)", () => {
    const home = fs.mkdtempSync(path.join(os.tmpdir(), "ca-token-"));
    assert.equal(readApiToken({}, home), undefined);
    fs.mkdirSync(path.join(home, ".codeagents"));
    const file = path.join(home, ".codeagents", "api_token");
    fs.writeFileSync(file, "first\n");
    assert.equal(readApiToken({}, home), "first");
    fs.writeFileSync(file, "second\n");
    const later = new Date(Date.now() + 5000);
    fs.utimesSync(file, later, later);
    assert.equal(readApiToken({}, home), "second");
    assert.equal(readApiToken({ CODEAGENTS_API_TOKEN: "env" }, home), "env");
    assert.deepEqual(authHeaders(undefined), {});
    assert.deepEqual(authHeaders("t"), { Authorization: "Bearer t" });
});

test("client sends the bearer token on JSON and NDJSON requests", async () => {
    const seen: (string | undefined)[] = [];
    const server = http.createServer((req, res) => {
        seen.push(req.headers.authorization);
        if (req.url === "/sessions/stream") {
            res.writeHead(200, { "Content-Type": "application/x-ndjson" });
            res.end('{"type":"ping"}\n');
            return;
        }
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end('{"projects": []}');
    });
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    const port = (server.address() as { port: number }).port;
    try {
        const client = new CodeAgentsClient(() => `http://127.0.0.1:${port}`, 5_000, () => "tok");
        assert.deepEqual(await client.listProjects(), []);
        const stream = client.openSessionsStream({ onEvent: () => undefined });
        await stream.ended;
        const anonymous = new CodeAgentsClient(() => `http://127.0.0.1:${port}`, 5_000, () => undefined);
        await anonymous.listProjects();
        assert.deepEqual(seen, ["Bearer tok", "Bearer tok", undefined]);
    } finally {
        server.close();
    }
});
