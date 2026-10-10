import { useState } from "react";
import { Button } from "../design-system/primitives";
import type { PendingTool } from "../lib/timeline";
import { Modal } from "./Modal";

/** How an approval is kept: once, or remembered for this workspace. */
export type RememberChoice = { remember: boolean; pattern: string | null };

export type RememberOption = RememberChoice & { id: "once" | "exact" | "pattern"; label: string };

function hostOf(args: string): string | null {
  try {
    const parsed = JSON.parse(args) as { url?: unknown };
    if (typeof parsed.url !== "string") return null;
    return new URL(parsed.url).hostname || null;
  } catch {
    return null;
  }
}

/**
 * The approval options the server supports for this call: always "Approve
 * once"; "Always allow …" when it can remember the approval (``remember_supported``);
 * "Always allow pattern …" only when it offered a shell pattern.
 */
export function rememberOptions(pending: PendingTool): RememberOption[] {
  const options: RememberOption[] = [
    { id: "once", label: "Approve once", remember: false, pattern: null },
  ];
  if (!pending.remember_supported) return options;
  let exact = `Always allow ${pending.name} in this workspace`;
  if (pending.name === "bash") exact = "Always allow this command";
  else if (pending.name === "web_fetch" || pending.name === "read_pdf") {
    const host = hostOf(pending.arguments);
    if (host) exact = `Always allow requests to ${host}`;
  }
  options.push({ id: "exact", label: exact, remember: true, pattern: null });
  if (pending.remember_pattern) {
    options.push({
      id: "pattern",
      label: `Always allow pattern ${pending.remember_pattern}`,
      remember: true,
      pattern: pending.remember_pattern,
    });
  }
  return options;
}

/**
 * Approval prompt for a ``tool_pending`` event of the open chat. Any window
 * may answer (``POST /chat/confirm``). "Later" (or Esc) only hides the
 * dialog — the tool card in the timeline keeps its Approve/Reject buttons.
 * Remembering is opt-in: "Approve once" is preselected.
 */
export function PermissionDialog({
  pending,
  chatTitle,
  onApprove,
  onReject,
  onLater,
}: {
  pending: PendingTool;
  chatTitle: string;
  onApprove: (choice: RememberChoice) => Promise<void> | void;
  onReject: () => Promise<void> | void;
  onLater: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const options = rememberOptions(pending);
  const [choiceId, setChoiceId] = useState<RememberOption["id"]>("once");
  const choice = options.find((o) => o.id === choiceId) ?? options[0]!;
  const run = async (fn: () => Promise<void> | void) => {
    setBusy(true);
    try {
      await fn();
    } finally {
      setBusy(false);
    }
  };
  return (
    <Modal className="permission-dialog" onClose={onLater} width={560}>
      <div className="dialog-eyebrow">Permission required · {chatTitle}</div>
      <h2 className="modal-title">
        Run <code>{pending.name}</code>?
      </h2>
      <p className="modal-body">{pending.warning || "The agent wants to run this tool."}</p>
      <pre className="permission-args">{pending.arguments || "(no arguments)"}</pre>
      {options.length > 1 ? (
        <fieldset className="permission-remember">
          {options.map((option) => (
            <label key={option.id}>
              <input
                checked={choice.id === option.id}
                name={`remember-${pending.decision_id}`}
                onChange={() => setChoiceId(option.id)}
                type="radio"
              />{" "}
              {option.id === "pattern" ? (
                <>
                  Always allow pattern <code>{option.pattern}</code>
                </>
              ) : (
                option.label
              )}
            </label>
          ))}
        </fieldset>
      ) : null}
      <div className="modal-actions">
        <Button onClick={onLater} type="button" variant="ghost">
          Later
        </Button>
        <Button disabled={busy} onClick={() => void run(onReject)} type="button" variant="danger">
          Reject
        </Button>
        {/* No autofocus: an Enter meant for the composer must never approve. */}
        <Button
          disabled={busy}
          onClick={() => void run(() => onApprove({ remember: choice.remember, pattern: choice.pattern }))}
          type="button"
          variant="primary"
        >
          {choice.remember ? "Approve and remember" : "Approve"}
        </Button>
      </div>
    </Modal>
  );
}
