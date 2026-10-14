import { useEffect, useRef, useState } from "react";
import { Button, Kbd } from "../design-system/primitives";
import type { PendingTool } from "../lib/timeline";
import { Modal } from "./Modal";
import "./RunInsights.css";

/** Enter is ignored this long after the prompt appears: an Enter typed for
 *  the composer just as the dialog opened must never approve. */
export const ENTER_GRACE_MS = 500;

export type PermissionKeyEvent = {
  key: string;
  repeat?: boolean;
  isComposing?: boolean;
  shiftKey?: boolean;
  metaKey?: boolean;
  ctrlKey?: boolean;
  altKey?: boolean;
  /** ``tagName`` (and ``type`` for inputs) of the focused element. */
  targetTag?: string;
  targetType?: string;
};

/**
 * Keyboard for the permission prompt: Enter approves with the selected
 * option ("Approve once" unless the user picked another), Esc rejects.
 * Enter on a focused button is left to the button; held-down or modified
 * Enter and Enter right after the prompt opened do nothing.
 */
export function permissionKeyAction(
  event: PermissionKeyEvent,
  state: { openedAt: number; now: number; busy: boolean },
): "approve" | "reject" | null {
  if (state.busy || event.isComposing) return null;
  if (event.key === "Escape") return "reject";
  if (event.key !== "Enter") return null;
  if (event.repeat || event.shiftKey || event.metaKey || event.ctrlKey || event.altKey) return null;
  if (state.now - state.openedAt < ENTER_GRACE_MS) return null;
  const tag = (event.targetTag ?? "").toUpperCase();
  if (tag === "BUTTON" || tag === "TEXTAREA" || tag === "SELECT" || tag === "A") return null;
  if (tag === "INPUT" && !["radio", "checkbox"].includes((event.targetType ?? "").toLowerCase())) return null;
  return "approve";
}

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
 * may answer (``POST /chat/confirm``). "Later" (or a click outside) only
 * hides the dialog — the tool card in the timeline keeps its
 * Approve/Reject buttons. Remembering is opt-in: "Approve once" is
 * preselected. Keys: Enter approves (see ``permissionKeyAction``), Esc
 * rejects, arrows move between the remember options.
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
  const approve = () => run(() => onApprove({ remember: choice.remember, pattern: choice.pattern }));

  // A new decision in the same dialog starts over: "once", fresh grace period.
  const openedAt = useRef(Date.now());
  useEffect(() => {
    openedAt.current = Date.now();
    setChoiceId("once");
  }, [pending.decision_id]);

  const keys = useRef({ busy, approve, reject: () => run(onReject) });
  keys.current = { busy, approve, reject: () => run(onReject) };
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const action = permissionKeyAction(
        {
          key: event.key,
          repeat: event.repeat,
          isComposing: event.isComposing,
          shiftKey: event.shiftKey,
          metaKey: event.metaKey,
          ctrlKey: event.ctrlKey,
          altKey: event.altKey,
          targetTag: target?.tagName,
          targetType: target instanceof HTMLInputElement ? target.type : undefined,
        },
        { openedAt: openedAt.current, now: Date.now(), busy: keys.current.busy },
      );
      if (!action) return;
      event.preventDefault();
      void (action === "approve" ? keys.current.approve() : keys.current.reject());
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <Modal className="permission-dialog" closeOnEscape={false} onClose={onLater} width={560}>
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
        <span className="permission-keys">
          <Kbd>Enter</Kbd> {choice.remember ? "approve and remember" : "approve once"} · <Kbd>Esc</Kbd> reject
        </span>
        <Button onClick={onLater} type="button" variant="ghost">
          Later
        </Button>
        <Button disabled={busy} onClick={() => void run(onReject)} type="button" variant="danger">
          Reject
        </Button>
        {/* No autofocus on a button: Enter goes through permissionKeyAction,
            which ignores an Enter typed for the composer as the prompt opens. */}
        <Button disabled={busy} onClick={() => void approve()} type="button" variant="primary">
          {choice.remember ? "Approve and remember" : "Approve"}
        </Button>
      </div>
    </Modal>
  );
}
