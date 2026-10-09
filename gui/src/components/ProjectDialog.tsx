import { useState, type FormEvent } from "react";
import { Button } from "../design-system/primitives";
import { basename } from "../lib/sessionsApi";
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
  onCreate: (root: string, name?: string) => Promise<void>;
  pickFolder: (() => Promise<string | null>) | null;
}) {
  const [root, setRoot] = useState("");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [browsing, setBrowsing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const trimmedRoot = root.trim();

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
    if (!trimmedRoot || busy) return;
    setBusy(true);
    setError(null);
    try {
      await onCreate(trimmedRoot, name.trim() || undefined);
      onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  };

  return (
    <Modal onClose={onClose} title="New project" width={520}>
      <form className="modal-form" onSubmit={(e) => void submit(e)}>
        <p className="modal-hint">
          A project is a working directory. Every chat in it runs its own agent in that folder, so
          several agents can work on different tasks side by side.
        </p>
        <label className="field">
          <span className="field-label">Folder</span>
          <div className="field-row">
            <input
              autoComplete="off"
              className="field-input mono"
              onChange={(e) => setRoot(e.target.value)}
              placeholder="~/CodeAgents/my-project"
              spellCheck={false}
              value={root}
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
            Absolute path or <code>~/…</code>. A missing folder is created if its parent exists.
          </span>
        </label>
        <label className="field">
          <span className="field-label">Name (optional)</span>
          <input
            autoComplete="off"
            className="field-input"
            onChange={(e) => setName(e.target.value)}
            placeholder={basename(trimmedRoot) || "defaults to the folder name"}
            spellCheck={false}
            value={name}
          />
        </label>
        {error ? <div className="modal-error">{error}</div> : null}
        <div className="modal-actions">
          <Button onClick={onClose} type="button" variant="ghost">
            Cancel
          </Button>
          <Button disabled={!trimmedRoot || busy} type="submit" variant="primary">
            {busy ? "Creating…" : "Create project"}
          </Button>
        </div>
      </form>
    </Modal>
  );
}
