/**
 * Inline completions (ghost text) from a local fill-in-the-middle model,
 * served by Ollama directly (`/api/generate` with `suffix`), not by the
 * CodeAgents backend. Window, request, clean-up and back-off live in
 * completion.ts; the HTTP call in ollama.ts.
 */
import * as vscode from "vscode";
import {
    buildCompletionWindow,
    buildGenerateRequest,
    classifyFailure,
    CompletionBackoff,
    CompletionSettings,
    FailureKind,
    isDocumentTooLarge,
    normalizeCompletionSettings,
    postProcessCompletion,
    pullCommand,
} from "./completion";
import { ollamaGenerate } from "./ollama";

const SECTION = "codeagents.completion";
const SCHEMES = new Set(["file", "untitled"]);
const REQUEST_TIMEOUT_MS = 20_000;

export function readCompletionSettings(): CompletionSettings {
    const c = vscode.workspace.getConfiguration(SECTION);
    return normalizeCompletionSettings({
        enabled: c.get("enabled"),
        model: c.get("model"),
        ollamaUrl: c.get("ollamaUrl"),
        maxTokens: c.get("maxTokens"),
        debounceMs: c.get("debounceMs"),
        prefixLines: c.get("prefixLines"),
        suffixLines: c.get("suffixLines"),
    });
}

/** "CodeAgents: Toggle Inline Completions". Writes where the effective value comes from. */
export async function toggleCompletions(): Promise<void> {
    const c = vscode.workspace.getConfiguration(SECTION);
    const next = !(c.get<boolean>("enabled") ?? true);
    await setCompletionsEnabled(next);
    vscode.window.setStatusBarMessage(`CodeAgents: inline completions ${next ? "on" : "off"}`, 3000);
}

async function setCompletionsEnabled(value: boolean): Promise<void> {
    const c = vscode.workspace.getConfiguration(SECTION);
    await c.update("enabled", value, vscode.ConfigurationTarget.Global);
    // A workspace value would keep overriding the user setting.
    if (c.inspect<boolean>("enabled")?.workspaceValue !== undefined) {
        await c.update("enabled", value, vscode.ConfigurationTarget.Workspace);
    }
}

/** Resolves true after `ms`, false as soon as the token is cancelled. */
function delay(ms: number, token: vscode.CancellationToken): Promise<boolean> {
    if (token.isCancellationRequested) {
        return Promise.resolve(false);
    }
    if (ms <= 0) {
        return Promise.resolve(true);
    }
    return new Promise((resolve) => {
        const timer = setTimeout(() => {
            sub.dispose();
            resolve(!token.isCancellationRequested);
        }, ms);
        const sub = token.onCancellationRequested(() => {
            clearTimeout(timer);
            sub.dispose();
            resolve(false);
        });
    });
}

const FAILURE_LABELS: Record<Exclude<FailureKind, "cancelled">, string> = {
    unreachable: "Ollama is not reachable",
    "model-missing": "the model is not installed",
    unsupported: "the model does not support fill-in-the-middle",
    timeout: "the request timed out",
    error: "the request failed",
};

export class InlineCompletionController implements vscode.InlineCompletionItemProvider, vscode.Disposable {
    private settings = readCompletionSettings();
    private readonly backoff = new CompletionBackoff();
    private inflight: AbortController | undefined;
    private seq = 0;
    private readonly disposables: vscode.Disposable[] = [];

    constructor(private readonly log: vscode.LogOutputChannel) {
        this.disposables.push(
            vscode.workspace.onDidChangeConfiguration((e) => {
                if (e.affectsConfiguration(SECTION)) {
                    this.settings = readCompletionSettings();
                    this.backoff.reset();
                    this.cancelInflight();
                    this.log.info(
                        `Inline completions ${this.settings.enabled ? "on" : "off"}: ${this.settings.model} at ${this.settings.ollamaUrl}`
                    );
                }
            })
        );
    }

    dispose(): void {
        this.cancelInflight();
        for (const d of this.disposables.splice(0)) {
            d.dispose();
        }
    }

    async provideInlineCompletionItems(
        document: vscode.TextDocument,
        position: vscode.Position,
        context: vscode.InlineCompletionContext,
        token: vscode.CancellationToken
    ): Promise<vscode.InlineCompletionItem[] | undefined> {
        const settings = this.settings;
        if (!this.applies(document, context, settings)) {
            return undefined;
        }
        const invoked = context.triggerKind === vscode.InlineCompletionTriggerKind.Invoke;
        if (invoked) {
            this.backoff.reset(); // an explicit request retries right away
        } else if (this.backoff.blocked) {
            return undefined;
        }
        // A newer request supersedes the one in flight.
        const seq = ++this.seq;
        this.cancelInflight();
        const version = document.version;
        if (!(await delay(invoked ? 0 : settings.debounceMs, token)) || seq !== this.seq || document.version !== version) {
            return undefined;
        }

        const window = buildCompletionWindow(
            { lineCount: document.lineCount, lineText: (i) => document.lineAt(i).text },
            position.line,
            position.character,
            settings
        );
        const body = buildGenerateRequest(window, settings);
        const controller = new AbortController();
        this.inflight = controller;
        const sub = token.onCancellationRequested(() => controller.abort());
        const started = Date.now();
        let raw: string;
        let truncated: boolean;
        try {
            const result = await ollamaGenerate(settings.ollamaUrl, body, {
                signal: controller.signal,
                timeoutMs: REQUEST_TIMEOUT_MS,
            });
            raw = result.response;
            truncated = result.doneReason === "length";
            if (this.backoff.succeed()) {
                this.log.info(`Inline completions: ${settings.model} is answering again.`);
            }
        } catch (err) {
            this.onFailure(err, settings);
            return undefined;
        } finally {
            sub.dispose();
            if (this.inflight === controller) {
                this.inflight = undefined;
            }
        }
        if (token.isCancellationRequested || seq !== this.seq || document.version !== version) {
            return undefined;
        }
        const text = postProcessCompletion(raw, {
            linePrefix: window.linePrefix,
            lineSuffix: window.lineSuffix,
            suffix: window.suffix,
            singleLine: window.singleLine,
            truncated,
            stop: body.options.stop,
        });
        this.log.trace(
            `completion ${Date.now() - started} ms, ${raw.length} → ${text.length} chars${truncated ? " (hit maxTokens)" : ""}`
        );
        if (!text) {
            return undefined;
        }
        const eol = document.eol === vscode.EndOfLine.CRLF ? "\r\n" : "\n";
        const insert = eol === "\n" ? text : text.replace(/\n/g, eol);
        return [new vscode.InlineCompletionItem(insert, new vscode.Range(position, position))];
    }

    private applies(
        document: vscode.TextDocument,
        context: vscode.InlineCompletionContext,
        settings: CompletionSettings
    ): boolean {
        if (!settings.enabled || !SCHEMES.has(document.uri.scheme)) {
            return false;
        }
        // The suggest widget is open: VS Code would only show text that extends its item.
        if (context.selectedCompletionInfo) {
            return false;
        }
        const editor = vscode.window.activeTextEditor;
        if (editor?.document === document && editor.selections.some((s) => !s.isEmpty)) {
            return false;
        }
        const end = document.lineAt(document.lineCount - 1).range.end;
        return !isDocumentTooLarge(document.offsetAt(end));
    }

    private cancelInflight(): void {
        this.inflight?.abort();
        this.inflight = undefined;
    }

    private onFailure(err: unknown, settings: CompletionSettings): void {
        const kind = classifyFailure(err instanceof Error ? err : { message: String(err) });
        if (kind === "cancelled") {
            return;
        }
        const { warn, log, pauseMs } = this.backoff.fail(kind, settings.model);
        if (log) {
            const msg = err instanceof Error ? err.message : String(err);
            this.log.warn(
                `Inline completions paused for ${Math.round(pauseMs / 1000)} s: ${FAILURE_LABELS[kind]} (${msg})`
            );
        }
        if (warn && kind === "model-missing") {
            void this.warnModelMissing(settings.model);
        } else if (warn && kind === "unsupported") {
            void vscode.window
                .showWarningMessage(
                    `CodeAgents: «${settings.model}» cannot fill in the middle, so it can't do inline completions. Use a base coder model such as qwen2.5-coder:1.5b-base.`,
                    "Open Settings"
                )
                .then((pick) =>
                    pick ? vscode.commands.executeCommand("workbench.action.openSettings", "codeagents.completion") : undefined
                );
        }
    }

    private async warnModelMissing(model: string): Promise<void> {
        const command = pullCommand(model);
        const pick = await vscode.window.showWarningMessage(
            `CodeAgents: the inline completion model «${model}» is not installed in Ollama. Run \`${command}\`.`,
            "Pull in Terminal",
            "Disable Inline Completions"
        );
        if (pick === "Pull in Terminal") {
            const terminal = vscode.window.createTerminal("ollama pull");
            terminal.show();
            terminal.sendText(command);
        } else if (pick === "Disable Inline Completions") {
            await setCompletionsEnabled(false);
        }
    }
}
