import { useState, type ReactNode } from "react";
import { Button } from "../design-system/primitives";

export function DialogFooter({ onClose, children }: { onClose: () => void; children?: ReactNode }) {
  return (
    <div className="modal-actions">
      {children}
      <Button data-autofocus onClick={onClose} variant="primary">Close</Button>
    </div>
  );
}

export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function useDialogAction({ keepBusyOnSuccess = false, onSettled }: {
  keepBusyOnSuccess?: boolean;
  onSettled?: () => void;
} = {}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run(action: () => void | Promise<unknown>, onSuccess?: () => void) {
    setBusy(true);
    setError(null);
    let succeeded = false;
    try {
      await action();
      onSuccess?.();
      succeeded = true;
    } catch (e) {
      setError(errorText(e));
    } finally {
      if (!succeeded || !keepBusyOnSuccess) setBusy(false);
      onSettled?.();
    }
  }

  return { busy, error, setError, run };
}
