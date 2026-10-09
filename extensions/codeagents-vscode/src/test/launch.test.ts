import assert from "node:assert/strict";
import { test } from "node:test";
import {
    buildLaunchSpec,
    hostAndPort,
    inferRepoFromExecutable,
    LaunchInputs,
    mergeNoProxy,
    quoteArg,
    substituteVariables,
    venvExecutable,
} from "../launch";

function inputs(over: Partial<LaunchInputs> = {}, existing: string[] = []): LaunchInputs {
    const set = new Set(existing);
    return {
        backendCommand: "",
        repoPath: "",
        serverUrl: "http://127.0.0.1:8765",
        workspaceFolder: "/work/app",
        platform: "darwin",
        exists: (p) => set.has(p),
        ...over,
    };
}

test("hostAndPort", () => {
    assert.deepEqual(hostAndPort("http://127.0.0.1:8765"), { host: "127.0.0.1", port: 8765 });
    assert.deepEqual(hostAndPort("http://localhost"), { host: "localhost", port: 80 });
    assert.deepEqual(hostAndPort("http://[::1]:9000/"), { host: "::1", port: 9000 });
});

test("substituteVariables replaces only known names", () => {
    assert.equal(
        substituteVariables("run --port ${port} --ws \"${workspaceFolder}\" ${unknown}", { port: "1", workspaceFolder: "/w" }),
        'run --port 1 --ws "/w" ${unknown}'
    );
});

test("custom backendCommand wins and is run through a shell", () => {
    const r = buildLaunchSpec(
        inputs({ backendCommand: "ca-services --workspace ${workspaceFolder} start --port ${port}", repoPath: "/repo" })
    );
    assert.ok(r.ok);
    assert.deepEqual(r.spec, {
        kind: "shell",
        command: "ca-services --workspace /work/app start --port 8765",
        display: "ca-services --workspace /work/app start --port 8765",
    });
});

test("repoPath → .venv executable with --gui-dir when the GUI is built", () => {
    const r = buildLaunchSpec(
        inputs({ repoPath: "/repo" }, ["/repo/.venv/bin/codeagents", "/repo/gui/dist/index.html"])
    );
    assert.ok(r.ok);
    assert.equal(r.spec.kind, "exec");
    if (r.spec.kind === "exec") {
        assert.equal(r.spec.file, "/repo/.venv/bin/codeagents");
        assert.deepEqual(r.spec.args, [
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
            "--workspace",
            "/work/app",
            "--gui-dir",
            "/repo/gui/dist",
        ]);
    }
    assert.deepEqual(r.warnings, []);
});

test("missing GUI build is a warning, not an error", () => {
    const r = buildLaunchSpec(inputs({ repoPath: "/repo" }, ["/repo/.venv/bin/codeagents"]));
    assert.ok(r.ok);
    assert.equal(r.warnings.length, 1);
    if (r.spec.kind === "exec") {
        assert.ok(!r.spec.args.includes("--gui-dir"));
    }
});

test("errors: not configured, venv missing, remote host", () => {
    const a = buildLaunchSpec(inputs());
    assert.equal(a.ok, false);
    assert.equal(!a.ok && a.reason, "not-configured");
    const b = buildLaunchSpec(inputs({ repoPath: "/repo" }));
    assert.equal(!b.ok && b.reason, "venv-missing");
    const c = buildLaunchSpec(inputs({ repoPath: "/repo", serverUrl: "http://10.0.0.5:8765" }));
    assert.equal(!c.ok && c.reason, "remote-host");
    // A custom command is allowed even for a remote URL (user knows best).
    assert.equal(buildLaunchSpec(inputs({ backendCommand: "ssh box codeagents serve", serverUrl: "http://10.0.0.5:8765" })).ok, true);
});

test("Windows layout", () => {
    assert.equal(venvExecutable("C:\\ca", "win32"), "C:\\ca\\.venv\\Scripts\\codeagents.exe");
    const r = buildLaunchSpec(
        inputs({ repoPath: "C:\\ca", platform: "win32", workspaceFolder: "C:\\work" }, [
            "C:\\ca\\.venv\\Scripts\\codeagents.exe",
            "C:\\ca\\gui\\dist\\index.html",
        ])
    );
    assert.ok(r.ok);
    if (r.spec.kind === "exec") {
        assert.equal(r.spec.args.at(-1), "C:\\ca\\gui\\dist");
    }
});

test("inferRepoFromExecutable", () => {
    assert.equal(inferRepoFromExecutable("/x/CodeAgents/.venv/bin/codeagents", "darwin"), "/x/CodeAgents");
    assert.equal(inferRepoFromExecutable("C:\\ca\\.venv\\Scripts\\codeagents.exe", "win32"), "C:\\ca");
    assert.equal(inferRepoFromExecutable("/usr/local/bin/codeagents", "linux"), undefined);
});

test("quoteArg", () => {
    assert.equal(quoteArg("/a/b-c_d.e", "darwin"), "/a/b-c_d.e");
    assert.equal(quoteArg("/My Projects/x", "darwin"), "'/My Projects/x'");
    assert.equal(quoteArg("it's", "linux"), "'it'\\''s'");
    assert.equal(quoteArg("C:\\My Dir", "win32"), '"C:\\My Dir"');
});

test("mergeNoProxy adds loopback hosts once", () => {
    assert.equal(mergeNoProxy(undefined), "localhost,127.0.0.1,::1");
    assert.equal(mergeNoProxy("corp.local, localhost"), "corp.local,localhost,127.0.0.1,::1");
});
