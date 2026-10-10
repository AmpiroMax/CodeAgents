/**
 * Lightbulb / Quick Fix entries for a non-empty selection: "CodeAgents:
 * Explain", "CodeAgents: Fix" and "CodeAgents: Write tests". Each runs the
 * matching command (commands.ts) with the document and the selected range.
 */
import * as vscode from "vscode";
import { SELECTION_ACTION_IDS, SELECTION_ACTIONS, SelectionActionId } from "./selectionActions";

const BASE_KIND = vscode.CodeActionKind.Empty.append("codeagents");

const KINDS: Record<SelectionActionId, vscode.CodeActionKind> = {
    explain: BASE_KIND.append("explain"),
    fix: vscode.CodeActionKind.QuickFix.append("codeagents"),
    tests: BASE_KIND.append("tests"),
};

export class SelectionCodeActionProvider implements vscode.CodeActionProvider {
    static readonly metadata: vscode.CodeActionProviderMetadata = {
        providedCodeActionKinds: [BASE_KIND, KINDS.fix],
    };

    provideCodeActions(
        document: vscode.TextDocument,
        range: vscode.Range | vscode.Selection,
        context: vscode.CodeActionContext
    ): vscode.CodeAction[] {
        // Only for a real selection, not for a diagnostic's range under an empty cursor.
        const editor = vscode.window.activeTextEditor;
        const selection = editor?.document === document ? editor.selection : range;
        if (selection.isEmpty) {
            return [];
        }
        const target = new vscode.Range(selection.start, selection.end);
        const actions: vscode.CodeAction[] = [];
        for (const id of SELECTION_ACTION_IDS) {
            const kind = KINDS[id];
            if (context.only && !context.only.contains(kind)) {
                continue;
            }
            const def = SELECTION_ACTIONS[id];
            const action = new vscode.CodeAction(def.title, kind);
            action.command = { command: def.command, title: def.title, arguments: [document.uri, target] };
            if (id === "fix") {
                action.diagnostics = context.diagnostics.filter(
                    (d) =>
                        d.severity === vscode.DiagnosticSeverity.Error ||
                        d.severity === vscode.DiagnosticSeverity.Warning
                );
            }
            actions.push(action);
        }
        return actions;
    }
}
