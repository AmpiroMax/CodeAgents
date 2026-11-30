import { useState, type FormEvent, type ReactNode } from "react";
import { Button } from "../design-system/primitives";
import { useDialogAction } from "./DialogActions";
import { Modal } from "./Modal";

export type ConfirmRequest = {
  title: string;
  message?: ReactNode;
  confirmLabel?: string;
  danger?: boolean;
  onConfirm: () => void | Promise<void>;
};

export type PromptRequest = {
  title: string;
  label?: string;
  initial: string;
  placeholder?: string;
  confirmLabel?: string;
  onSubmit: (value: string) => void | Promise<void>;
};

/** Yes/no dialog (replaces ``window.confirm``). */
export function ConfirmDialog({
  request,
  onClose,
}: {
  request: ConfirmRequest;
  onClose: () => void;
}) {
  const { busy, error, run } = useDialogAction({ keepBusyOnSuccess: true });

  return (
    <Modal onClose={onClose} title={request.title}>
      {request.message ? <div className="modal-body">{request.message}</div> : null}
      {error ? <div className="modal-error">{error}</div> : null}
      <div className="modal-actions">
        <Button data-autofocus onClick={onClose} type="button" variant="ghost">
          Cancel
        </Button>
        <Button
          disabled={busy}
          onClick={() => void run(() => request.onConfirm(), onClose)}
          type="button"
          variant={request.danger ? "danger" : "primary"}
        >
          {request.confirmLabel ?? "OK"}
        </Button>
      </div>
    </Modal>
  );
}

/** Single text field dialog (replaces ``window.prompt``). */
export function PromptDialog({
  request,
  onClose,
}: {
  request: PromptRequest;
  onClose: () => void;
}) {
  const [value, setValue] = useState(request.initial);
  const { busy, error, run } = useDialogAction({ keepBusyOnSuccess: true });
  const trimmed = value.trim();

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!trimmed || busy) return;
    if (trimmed === request.initial.trim()) {
      onClose();
      return;
    }
    await run(() => request.onSubmit(trimmed), onClose);
  };

  return (
    <Modal onClose={onClose} title={request.title}>
      <form className="modal-form" onSubmit={(e) => void submit(e)}>
        <label className="field">
          {request.label ? <span className="field-label">{request.label}</span> : null}
          <input
            autoComplete="off"
            className="field-input"
            onChange={(e) => setValue(e.target.value)}
            onFocus={(e) => e.currentTarget.select()}
            placeholder={request.placeholder}
            spellCheck={false}
            value={value}
          />
        </label>
        {error ? <div className="modal-error">{error}</div> : null}
        <div className="modal-actions">
          <Button onClick={onClose} type="button" variant="ghost">
            Cancel
          </Button>
          <Button disabled={!trimmed || busy} type="submit" variant="primary">
            {request.confirmLabel ?? "Save"}
          </Button>
        </div>
      </form>
    </Modal>
  );
}
