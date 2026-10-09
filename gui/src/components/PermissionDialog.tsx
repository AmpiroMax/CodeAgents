import { useState } from "react";
import { Button } from "../design-system/primitives";
import type { PendingTool } from "../lib/timeline";
import { Modal } from "./Modal";

/**
 * Approval prompt for a ``tool_pending`` event of the open chat. Any window
 * may answer (``POST /chat/confirm``). "Later" (or Esc) only hides the
 * dialog — the tool card in the timeline keeps its Approve/Reject buttons.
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
  onApprove: () => Promise<void> | void;
  onReject: () => Promise<void> | void;
  onLater: () => void;
}) {
  const [busy, setBusy] = useState(false);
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
      <div className="modal-actions">
        <Button onClick={onLater} type="button" variant="ghost">
          Later
        </Button>
        <Button disabled={busy} onClick={() => void run(onReject)} type="button" variant="danger">
          Reject
        </Button>
        {/* No autofocus: an Enter meant for the composer must never approve. */}
        <Button disabled={busy} onClick={() => void run(onApprove)} type="button" variant="primary">
          Approve
        </Button>
      </div>
    </Modal>
  );
}
