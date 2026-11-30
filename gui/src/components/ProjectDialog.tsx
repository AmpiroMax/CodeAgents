import { useState, type ChangeEvent, type FormEvent } from "react";
import { Button } from "../design-system/primitives";
import { basename } from "../lib/sessionsApi";
import { useDialogAction } from "./DialogActions";
import { Modal } from "./Modal";

/**
 * "New project" — a project is one shared working directory; all of its
 * chats run their agents in that folder. ``pickFolder`` is the native
 * NSOpenPanel bridge (null outside the macOS app → no Browse button).
 */
export function ProjectDialog({
  onClose,
  onCreate,
  pickFolder,
}: {
  onClose: () => void;
  onCreate: (root: string | null, name?: string) => Promise<void>;
  pickFolder: (() => Promise<string | null>) | null;
}) {
  const [root, setRoot] = useState("");
  const [name, setName] = useState("");
  const [browsing, setBrowsing] = useState(false);
  const { busy, error, setError, run } = useDialogAction({ keepBusyOnSuccess: true });
  const field = (value: string, setValue: (value: string) => void) => ({
    autoComplete: "off", spellCheck: false, value,
    onChange: (event: ChangeEvent<HTMLInputElement>) => setValue(event.target.value),
  });
  const trimmedRoot = root.trim();

  const canSubmit = !!(name.trim() || trimmedRoot) && !busy && !browsing;

  const browse = async () => {
    if (!pickFolder) return;
    setBrowsing(true);
    try {
      const picked = await pickFolder();
      if (picked) {
        setRoot(picked);
        setError(null);
      }
    } finally {
      setBrowsing(false);
    }
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!canSubmit) return;
    await run(() => onCreate(trimmedRoot || null, name.trim() || undefined), onClose);
  };

  return (
    <Modal onClose={onClose} title="New project" width={520}>
      <form className="modal-form" onSubmit={(e) => void submit(e)}>
        <label className="field">
          <span className="field-label">Project name</span>
          <input
            autoFocus
            {...field(name, setName)}
            className="field-input"
            placeholder={basename(trimmedRoot) || "My project"}
          />
        </label>
        <label className="field">
          <span className="field-label">Custom folder (optional)</span>
          <div className="field-row">
            <input
              {...field(root, setRoot)}
              className="field-input mono"
              placeholder="Choose a different location…"
            />
            {pickFolder ? (
              <Button
                disabled={browsing}
                onClick={() => void browse()}
                type="button"
                variant="default"
              >
                {browsing ? "Choosing…" : "Browse…"}
              </Button>
            ) : null}
          </div>
          <span className="field-help">
            Leave blank to create a folder named after your project in <code>~/Documents/CodeAgents/</code>.
          </span>
        </label>
        {error ? <div className="modal-error">{error}</div> : null}
        <div className="modal-actions">
          <Button onClick={onClose} type="button" variant="ghost">
            Cancel
          </Button>
          <Button disabled={!canSubmit} type="submit" variant="primary">
            {busy ? "Creating…" : "Create project"}
          </Button>
        </div>
      </form>
    </Modal>
  );
}
