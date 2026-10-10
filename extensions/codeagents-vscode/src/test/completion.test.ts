import assert from "node:assert/strict";
import { test } from "node:test";
import {
    buildCompletionWindow,
    buildGenerateRequest,
    classifyFailure,
    COMPLETION_NUM_CTX,
    CompletionBackoff,
    cutAtStop,
    DEFAULT_COMPLETION_SETTINGS,
    FIM_STOP_TOKENS,
    isDocumentTooLarge,
    normalizeCompletionSettings,
    PostProcessContext,
    postProcessCompletion,
    pullCommand,
    TextLines,
    windowAlignment,
} from "../completion";

function doc(text: string): TextLines {
    const lines = text.split("\n");
    return { lineCount: lines.length, lineText: (i) => lines[i] ?? "" };
}

function numbered(n: number, width = 0): TextLines {
    return { lineCount: n, lineText: (i) => `L${i}`.padEnd(width, "x") };
}

const WIDE = { prefixLines: 300, suffixLines: 100 };

// ── settings ──

test("normalizeCompletionSettings fills defaults and clamps", () => {
    assert.deepEqual(normalizeCompletionSettings({}), DEFAULT_COMPLETION_SETTINGS);
    assert.deepEqual(DEFAULT_COMPLETION_SETTINGS, {
        enabled: true,
        model: "qwen2.5-coder:1.5b-base",
        ollamaUrl: "http://127.0.0.1:11434",
        maxTokens: 128,
        debounceMs: 250,
        prefixLines: 300,
        suffixLines: 100,
    });
    const s = normalizeCompletionSettings({
        enabled: false,
        model: "  starcoder2:3b ",
        ollamaUrl: "http://gpu-box:11434//",
        maxTokens: 99999,
        debounceMs: -5,
        prefixLines: "40",
        suffixLines: 12.7,
    });
    assert.deepEqual(s, {
        enabled: false,
        model: "starcoder2:3b",
        ollamaUrl: "http://gpu-box:11434",
        maxTokens: 2048,
        debounceMs: 0,
        prefixLines: 40,
        suffixLines: 12,
    });
    assert.equal(normalizeCompletionSettings({ model: "", maxTokens: "abc", enabled: "yes" }).model, "qwen2.5-coder:1.5b-base");
    assert.equal(normalizeCompletionSettings({ maxTokens: "abc" }).maxTokens, 128);
    assert.equal(normalizeCompletionSettings({ enabled: "yes" }).enabled, true);
});

test("isDocumentTooLarge", () => {
    assert.equal(isDocumentTooLarge(10), false);
    assert.equal(isDocumentTooLarge(1_000_000), false);
    assert.equal(isDocumentTooLarge(1_000_001), true);
    assert.equal(isDocumentTooLarge(11, 10), true);
});

// ── window ──

test("window splits the cursor line into prefix and suffix", () => {
    const w = buildCompletionWindow(doc("a\nbcde\nf"), 1, 2, WIDE);
    assert.equal(w.prefix, "a\nbc");
    assert.equal(w.suffix, "de\nf");
    assert.equal(w.linePrefix, "bc");
    assert.equal(w.lineSuffix, "de");
    assert.equal(w.startLine, 0);
    assert.equal(w.singleLine, true);
});

test("window: end of line or only whitespace after the cursor allows multi-line", () => {
    assert.equal(buildCompletionWindow(doc("def f():\n    "), 0, 8, WIDE).singleLine, false);
    assert.equal(buildCompletionWindow(doc("x = 1   \ny"), 0, 5, WIDE).singleLine, false);
    const first = buildCompletionWindow(doc("abc"), 0, 0, WIDE);
    assert.equal(first.prefix, "");
    assert.equal(first.suffix, "abc");
    const last = buildCompletionWindow(doc("a\nb\n"), 2, 0, WIDE);
    assert.equal(last.prefix, "a\nb\n");
    assert.equal(last.suffix, "");
});

test("window: line limits with an aligned first line", () => {
    assert.equal(windowAlignment(300), 32);
    assert.equal(windowAlignment(80), 10);
    assert.equal(windowAlignment(5), 1);
    assert.equal(windowAlignment(0), 1);
    const d = numbered(1000);
    const w = buildCompletionWindow(d, 500, 0, WIDE);
    // 500 - 300 = 200 → next multiple of 32 = 224
    assert.equal(w.startLine, 224);
    assert.ok(w.prefix.startsWith("L224\nL225\n"));
    assert.ok(w.prefix.endsWith("L499\n"));
    assert.equal(w.prefix.split("\n").length, 500 - 224 + 1);
    // the cursor line plus 100 below
    assert.ok(w.suffix.startsWith("L500\nL501\n"));
    assert.ok(w.suffix.endsWith("\nL600"));
    assert.equal(w.suffix.split("\n").length, 101);
});

test("window: the first line stays put while the cursor moves nearby", () => {
    const d = numbered(2000);
    const starts = [493, 500, 510, 524].map((line) => buildCompletionWindow(d, line, 0, WIDE).startLine);
    assert.deepEqual(starts, [224, 224, 224, 224]);
    assert.equal(buildCompletionWindow(d, 525, 0, WIDE).startLine, 256);
    // Small windows are exact.
    assert.equal(buildCompletionWindow(d, 525, 0, { prefixLines: 5, suffixLines: 0 }).startLine, 520);
    assert.equal(buildCompletionWindow(d, 525, 0, { prefixLines: 5, suffixLines: 0 }).suffix, "L525");
    // Near the top nothing is cut.
    assert.equal(buildCompletionWindow(d, 120, 0, WIDE).startLine, 0);
});

test("window: character caps drop whole lines (prefix from the top, suffix from the bottom)", () => {
    const d = numbered(1000, 99); // 99 chars + "\n" = 100 per line
    const w = buildCompletionWindow(d, 500, 0, { ...WIDE, maxPrefixChars: 1000, maxSuffixChars: 450 });
    // 10 lines fit; the next aligned line (512) is past the cursor, so no snapping.
    assert.equal(w.startLine, 490);
    assert.equal(w.prefix.length, 1000);
    assert.ok(w.prefix.startsWith(d.lineText(490) + "\n"), "starts at a line boundary");
    assert.ok(w.prefix.endsWith(d.lineText(499) + "\n"));
    assert.equal(w.suffix.split("\n").length, 4); // 99 + 3 × 100 ≤ 450
    assert.ok(w.suffix.length <= 450);
    // 100 lines fit (from 400); snapping to 416 keeps 84 of them, more than half.
    const snapped = buildCompletionWindow(d, 500, 0, { ...WIDE, maxPrefixChars: 10_000 });
    assert.equal(snapped.startLine, 416);
    assert.equal(snapped.prefix.length, 8400);
    assert.equal(buildCompletionWindow(d, 510, 0, { ...WIDE, maxPrefixChars: 10_000 }).startLine, 416);
});

test("window: one huge line is sliced around the cursor", () => {
    const line = "a".repeat(30_000) + "b".repeat(20_000);
    const w = buildCompletionWindow(doc(`first\n${line}\nlast`), 1, 30_000, WIDE);
    assert.equal(w.prefix, "a".repeat(12_000));
    assert.equal(w.suffix, "b".repeat(4_000));
    assert.equal(w.startLine, 1);
});

// ── request ──

test("buildGenerateRequest: FIM body for Ollama /api/generate", () => {
    const body = buildGenerateRequest(
        { prefix: "def add(a, b):\n    ", suffix: "\n\nprint(add(1, 2))", singleLine: false },
        { model: "qwen2.5-coder:1.5b-base", maxTokens: 64 }
    );
    assert.deepEqual(body, {
        model: "qwen2.5-coder:1.5b-base",
        prompt: "def add(a, b):\n    ",
        suffix: "\n\nprint(add(1, 2))",
        stream: false,
        keep_alive: "30m",
        options: {
            num_predict: 64,
            num_ctx: COMPLETION_NUM_CTX,
            temperature: 0.2,
            top_p: 0.9,
            stop: [...FIM_STOP_TOKENS, "\n\n\n"],
        },
    });
    assert.equal("raw" in body, false);
    const single = buildGenerateRequest({ prefix: "f(", suffix: ")", singleLine: true }, { model: "m", maxTokens: 8 });
    assert.equal(single.options.stop.at(-1), "\n");
    assert.ok(single.options.stop.includes("<|endoftext|>"));
    assert.ok(single.options.stop.includes("<|file_sep|>"));
});

// ── post-processing ──

const EOL_CTX: PostProcessContext = { linePrefix: "", lineSuffix: "", suffix: "", singleLine: false };

test("postProcessCompletion trims and drops empty results", () => {
    assert.equal(postProcessCompletion("return a + b  \n\n", EOL_CTX), "return a + b");
    assert.equal(postProcessCompletion("   \n\t\n", EOL_CTX), "");
    assert.equal(postProcessCompletion("", EOL_CTX), "");
    assert.equal(postProcessCompletion("\n    x = 1", EOL_CTX), "\n    x = 1");
    assert.equal(postProcessCompletion("a\r\nb\r\n", EOL_CTX), "a\nb");
});

test("postProcessCompletion cuts at stop sequences that leaked into the text", () => {
    assert.equal(postProcessCompletion("foo()<|endoftext|>bar", EOL_CTX), "foo()");
    assert.equal(postProcessCompletion("x<|file_sep|>other.py\n...", EOL_CTX), "x");
    assert.equal(postProcessCompletion("<|fim_middle|>junk", EOL_CTX), "");
    assert.equal(cutAtStop("a STOP b stop", ["stop", "STOP", ""]), "a ");
    assert.equal(postProcessCompletion("a;END", { ...EOL_CTX, stop: ["END"] }), "a;");
});

test("postProcessCompletion: single-line mode keeps only the first line", () => {
    const ctx: PostProcessContext = { linePrefix: "if (", lineSuffix: ") {", suffix: ") {\n}", singleLine: true };
    assert.equal(postProcessCompletion("x > 0\n  more", ctx), "x > 0");
    // Re-typed rest of the line is dropped…
    assert.equal(postProcessCompletion("x > 0) {", ctx), "x > 0");
    // …but a single closing bracket may be a needed extra one.
    const call: PostProcessContext = { linePrefix: "foo(bar(", lineSuffix: ")", suffix: ")\n", singleLine: true };
    assert.equal(postProcessCompletion("x)", call), "x)");
});

test("postProcessCompletion drops text that only repeats the suffix", () => {
    const ctx: PostProcessContext = { linePrefix: "print(", lineSuffix: ")", suffix: ")\nnext()", singleLine: true };
    assert.equal(postProcessCompletion(")", ctx), "");
    const block: PostProcessContext = {
        linePrefix: "function f() {",
        lineSuffix: "",
        suffix: "\n    return 1;\n}",
        singleLine: false,
    };
    assert.equal(postProcessCompletion("\n    return 1;", block), "");
});

test("postProcessCompletion stops where the model starts re-typing the code below", () => {
    const ctx: PostProcessContext = {
        linePrefix: "function f() {",
        lineSuffix: "",
        suffix: "\n\n    return a;\n}\n",
        singleLine: false,
    };
    assert.equal(
        postProcessCompletion("\n    const a = 1;\n    return a;\n}\n\nfunction g() {}", ctx),
        "\n    const a = 1;"
    );
    // Same text at another indentation is not the suffix.
    const nested: PostProcessContext = { linePrefix: "    if (x) {", lineSuffix: "", suffix: "\n}", singleLine: false };
    assert.equal(postProcessCompletion("\n        y();\n    }", nested), "\n        y();\n    }");
    // On a blank indented line, line 0 plus the indentation is compared.
    const blank: PostProcessContext = {
        linePrefix: "    ",
        lineSuffix: "",
        suffix: "\n    return total;\n",
        singleLine: false,
    };
    assert.equal(postProcessCompletion("return total;", blank), "");
    assert.equal(postProcessCompletion("total += x;\n    return total;", blank), "total += x;");
});

test("postProcessCompletion drops the unfinished last line when num_predict was hit", () => {
    assert.equal(postProcessCompletion("\n    a();\n    b(c, ", { ...EOL_CTX, truncated: true }), "\n    a();");
    assert.equal(postProcessCompletion("a(b, c", { ...EOL_CTX, truncated: true }), "a(b, c");
    const single: PostProcessContext = { linePrefix: "x = ", lineSuffix: ";", suffix: ";", singleLine: true, truncated: true };
    assert.equal(postProcessCompletion("compute(1, 2", single), "compute(1, 2");
});

// ── failures ──

test("classifyFailure", () => {
    assert.equal(classifyFailure({ name: "AbortError", message: "aborted" }), "cancelled");
    assert.equal(classifyFailure({ code: "ABORT_ERR" }), "cancelled");
    assert.equal(classifyFailure({ status: 0, code: "ECONNREFUSED" }), "unreachable");
    assert.equal(classifyFailure({ status: 0 }), "unreachable");
    assert.equal(classifyFailure({ code: "ENOTFOUND" }), "unreachable");
    assert.equal(classifyFailure({ status: 0, code: "ETIMEDOUT" }), "timeout");
    assert.equal(
        classifyFailure({ status: 404, body: { error: 'model "qwen2.5-coder:1.5b-base" not found, try pulling it first' } }),
        "model-missing"
    );
    assert.equal(classifyFailure({ status: 404, message: "HTTP 404: model 'x' not found" }), "model-missing");
    assert.equal(classifyFailure({ status: 404, body: "404 page not found" }), "error");
    assert.equal(
        classifyFailure({ status: 400, body: { error: "registry.ollama.ai/library/llama3:latest does not support insert" } }),
        "unsupported"
    );
    assert.equal(classifyFailure({ status: 400, body: { error: '"qwen3-embedding:0.6b" does not support generate' } }), "unsupported");
    assert.equal(classifyFailure({ status: 400, body: { error: "invalid options" } }), "error");
    assert.equal(classifyFailure({ status: 500, body: { error: "out of memory" } }), "error");
    assert.equal(classifyFailure({ message: "Unexpected token" }), "error");
});

test("CompletionBackoff pauses, warns once per model and logs on changes only", () => {
    let now = 1_000;
    const b = new CompletionBackoff(() => now);
    assert.equal(b.blocked, false);

    assert.deepEqual(b.fail("unreachable", "m"), { warn: false, log: true, pauseMs: 30_000 });
    assert.equal(b.blocked, true);
    now += 29_999;
    assert.equal(b.blocked, true);
    now += 1;
    assert.equal(b.blocked, false);
    assert.equal(b.fail("unreachable", "m").log, false, "same failure again: no new log line");

    assert.deepEqual(b.fail("model-missing", "m"), { warn: true, log: true, pauseMs: 60_000 });
    assert.equal(b.fail("model-missing", "m").warn, false, "one warning per session");
    b.reset();
    assert.equal(b.blocked, false);
    assert.equal(b.fail("model-missing", "m").warn, false, "reset keeps the warning history");
    assert.equal(b.fail("model-missing", "other").warn, true, "another model warns again");
    assert.equal(b.fail("unsupported", "m").warn, true);

    assert.equal(b.succeed(), true);
    assert.equal(b.blocked, false);
    assert.equal(b.succeed(), false);
    assert.deepEqual(b.fail("cancelled", "m"), { warn: false, log: false, pauseMs: 0 });
    assert.equal(b.blocked, false);
    b.fail("timeout", "m");
    assert.equal(b.remainingMs, 10_000);
});

test("pullCommand quotes only odd model names", () => {
    assert.equal(pullCommand("qwen2.5-coder:1.5b-base"), "ollama pull qwen2.5-coder:1.5b-base");
    assert.equal(pullCommand("hf.co/org/model:Q4_K_M"), "ollama pull hf.co/org/model:Q4_K_M");
    assert.equal(pullCommand("x; rm -rf ~"), "ollama pull 'x; rm -rf ~'");
    assert.equal(pullCommand("it's"), "ollama pull 'it'\\''s'");
});
