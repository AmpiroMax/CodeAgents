import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as path from "node:path";
import { test } from "node:test";
import { DEFAULT_COMPLETION_SETTINGS } from "../completion";
import {
    DiagnosticInfo,
    formatDiagnostic,
    formatSelectionActionPrompt,
    problemsInSpan,
    SELECTION_ACTION_IDS,
    SELECTION_ACTIONS,
    spansOverlap,
} from "../selectionActions";

function diag(
    severity: DiagnosticInfo["severity"],
    startLine: number,
    startCharacter: number,
    endLine: number,
    endCharacter: number,
    message = `${severity} ${startLine}`,
    extra: Partial<DiagnosticInfo> = {}
): DiagnosticInfo {
    return { severity, message, startLine, startCharacter, endLine, endCharacter, ...extra };
}

test("each action targets the right session mode", () => {
    assert.equal(SELECTION_ACTIONS.explain.mode, "ask");
    assert.equal(SELECTION_ACTIONS.fix.mode, "agent");
    assert.equal(SELECTION_ACTIONS.tests.mode, "agent");
    assert.deepEqual(
        SELECTION_ACTION_IDS.map((id) => SELECTION_ACTIONS[id].title),
        ["CodeAgents: Explain", "CodeAgents: Fix", "CodeAgents: Write tests"]
    );
});

test("explain prompt: instruction, location, language and fenced code", () => {
    const text = formatSelectionActionPrompt({
        action: "explain",
        displayPath: "src/app.ts",
        startLine: 10,
        endLine: 12,
        languageId: "typescript",
        code: "const a = 1;\nconst b = a + 1;\n\n",
    });
    assert.equal(
        text,
        `${SELECTION_ACTIONS.explain.instruction}\n\n` +
            "File: `src/app.ts`, lines 10-12 (typescript)\n```typescript\nconst a = 1;\nconst b = a + 1;\n```"
    );
    assert.match(text, /^Explain what the following code does/);
});

test("fix prompt lists the problems in the selection, or says there are none", () => {
    const withProblems = formatSelectionActionPrompt({
        action: "fix",
        displayPath: "pkg/util.py",
        startLine: 7,
        endLine: 7,
        languageId: "python",
        code: "return x / y",
        diagnostics: [diag("error", 6, 11, 6, 12, '"y" is not defined', { source: "Pylance", code: "reportUndefinedVariable" })],
    });
    assert.equal(
        withProblems,
        `${SELECTION_ACTIONS.fix.instruction}\n\n` +
            "File: `pkg/util.py`, line 7 (python)\n```python\nreturn x / y\n```\n\n" +
            "VS Code reports these problems in the selection:\n" +
            '- error at line 7:12 [Pylance reportUndefinedVariable]: "y" is not defined'
    );
    assert.match(withProblems, /^Find and fix the bug\(s\)/);
    const clean = formatSelectionActionPrompt({
        action: "fix",
        displayPath: "a.go",
        startLine: 1,
        endLine: 2,
        languageId: "go",
        code: "x",
    });
    assert.ok(clean.endsWith("\n\nVS Code reports no errors or warnings in the selection."));
});

test("write-tests prompt asks for the project's framework and test location", () => {
    const text = formatSelectionActionPrompt({
        action: "tests",
        displayPath: "lib/parse.rs",
        startLine: 3,
        endLine: 30,
        languageId: "rust",
        code: "fn parse() {}",
        diagnostics: [diag("error", 3, 0, 3, 1)], // ignored for tests
        unsaved: true,
    });
    assert.match(text, /^Write unit tests/);
    assert.match(text, /existing test framework/);
    assert.match(text, /where the project keeps its tests/);
    assert.ok(text.includes("File: `lib/parse.rs`, lines 3-30 (rust)\n```rust\nfn parse() {}\n```"));
    assert.ok(!text.includes("VS Code reports"));
    assert.ok(text.endsWith("Note: the file has unsaved changes in the editor; the code above is the editor's version."));
});

test("prompt fences grow past backticks and map language ids", () => {
    const text = formatSelectionActionPrompt({
        action: "explain",
        displayPath: "README.md",
        startLine: 1,
        endLine: 3,
        languageId: "typescriptreact",
        code: "```\nx\n```",
    });
    assert.ok(text.includes("(typescriptreact)\n````tsx\n```\nx\n```\n````"));
    const plain = formatSelectionActionPrompt({
        action: "explain",
        displayPath: "untitled:Untitled-1",
        startLine: 1,
        endLine: 1,
        languageId: "",
        code: "hello",
    });
    assert.ok(plain.endsWith("File: `untitled:Untitled-1`, line 1 (plaintext)\n```\nhello\n```"));
});

test("spansOverlap: touching is not overlapping; empty ranges inside count", () => {
    const sel = { startLine: 10, startCharacter: 4, endLine: 12, endCharacter: 0 };
    assert.equal(spansOverlap(diag("error", 11, 0, 11, 5), sel), true);
    assert.equal(spansOverlap(diag("error", 9, 0, 10, 5), sel), true, "starts before, ends inside");
    assert.equal(spansOverlap(diag("error", 5, 0, 20, 0), sel), true, "covers the selection");
    assert.equal(spansOverlap(diag("error", 10, 0, 10, 4), sel), false, "ends where the selection starts");
    assert.equal(spansOverlap(diag("error", 12, 0, 12, 9), sel), false, "starts where the selection ends");
    assert.equal(spansOverlap(diag("error", 13, 0, 13, 1), sel), false);
    assert.equal(spansOverlap(diag("error", 11, 3, 11, 3), sel), true, "empty, inside");
    assert.equal(spansOverlap(diag("error", 10, 4, 10, 4), sel), true, "empty, at the start");
    assert.equal(spansOverlap(diag("error", 10, 3, 10, 3), sel), false, "empty, before");
});

test("problemsInSpan keeps errors and warnings in range, errors first, capped", () => {
    const sel = { startLine: 0, startCharacter: 0, endLine: 50, endCharacter: 0 };
    const picked = problemsInSpan(
        [
            diag("warning", 3, 0, 3, 1, "w3"),
            diag("information", 1, 0, 1, 1, "info"),
            diag("hint", 2, 0, 2, 1, "hint"),
            diag("error", 9, 0, 9, 1, "e9"),
            diag("error", 4, 0, 4, 1, "e4"),
            diag("error", 70, 0, 70, 1, "outside"),
        ],
        sel
    );
    assert.deepEqual(
        picked.map((d) => d.message),
        ["e4", "e9", "w3"]
    );
    const many = Array.from({ length: 30 }, (_, i) => diag("warning", i, 0, i, 1));
    assert.equal(problemsInSpan(many, sel).length, 20);
});

test("formatDiagnostic: 1-based position, origin and indented continuation lines", () => {
    assert.equal(formatDiagnostic(diag("warning", 0, 0, 0, 3, "unused")), "- warning at line 1:1: unused");
    assert.equal(
        formatDiagnostic(diag("error", 41, 8, 41, 20, "Type 'string' is not assignable\n  to type 'number'.", { source: "ts", code: 2322 })),
        "- error at line 42:9 [ts 2322]: Type 'string' is not assignable\n    to type 'number'."
    );
});

// ── package.json stays in sync with the code ──

interface Manifest {
    contributes: {
        commands: { command: string }[];
        menus: Record<string, { command: string; when?: string }[]>;
        configuration: { properties: Record<string, { default?: unknown }> };
    };
}

const manifest = JSON.parse(
    fs.readFileSync(path.join(__dirname, "..", "..", "package.json"), "utf8")
) as Manifest;

test("package.json declares the selection commands in the palette and editor menu", () => {
    const declared = new Set(manifest.contributes.commands.map((c) => c.command));
    for (const id of SELECTION_ACTION_IDS) {
        const command = SELECTION_ACTIONS[id].command;
        assert.ok(declared.has(command), `${command} in contributes.commands`);
        for (const menu of ["editor/context", "commandPalette"]) {
            const entry = manifest.contributes.menus[menu]?.find((m) => m.command === command);
            assert.equal(entry?.when, "editorHasSelection", `${command} in ${menu}`);
        }
    }
    assert.ok(declared.has("codeagents.toggleCompletions"));
});

test("package.json completion defaults match the code", () => {
    const props = manifest.contributes.configuration.properties;
    for (const [key, value] of Object.entries(DEFAULT_COMPLETION_SETTINGS)) {
        assert.deepEqual(props[`codeagents.completion.${key}`]?.default, value, key);
    }
});
