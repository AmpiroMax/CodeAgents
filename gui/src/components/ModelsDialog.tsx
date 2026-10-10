import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { Button, StatusIcon } from "../design-system/primitives";
import {
  CONTEXT_CHOICES,
  FIT_TEXT,
  ModelsApiError,
  deleteModel,
  fetchLocalModels,
  fitTooltip,
  formatBytes,
  formatContext,
  initialPull,
  pullModel,
  unloadModel,
  type LocalModel,
  type ModelsInventory,
  type PullState,
} from "../lib/localModels";
import { Modal } from "./Modal";
import "./devux.css";

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

function DiskLine({ inv }: { inv: ModelsInventory }) {
  const { disk, memory_limit: limit } = inv;
  return (
    <div className="models-summary">
      <span title={`limit source: ${limit.source}`}>
        GPU memory: <strong>{formatBytes(limit.bytes)}</strong>
        {limit.ram_bytes ? ` of ${formatBytes(limit.ram_bytes)} RAM` : null}
      </span>
      <span className={disk.low ? "models-disk low" : "models-disk"} title={disk.path}>
        Disk free: <strong>{formatBytes(disk.free_bytes)}</strong> of {formatBytes(disk.total_bytes)}
      </span>
    </div>
  );
}

function ModelRow({
  model,
  limitBytes,
  busy,
  onDelete,
  onUnload,
}: {
  model: LocalModel;
  limitBytes: number;
  busy: boolean;
  onDelete: (m: LocalModel) => Promise<void>;
  onUnload: (m: LocalModel) => Promise<void>;
}) {
  const [confirming, setConfirming] = useState(false);
  const facts = [model.parameter_size, model.quantization, model.family].filter(Boolean).join(" · ");
  return (
    <li className="model-row" data-fit={model.fit}>
      <div className="model-head">
        <span className="model-name">{model.name}</span>
        {model.loaded ? (
          <span className="provider-tag" title={`in memory: ${formatBytes(model.loaded.vram_bytes)}`}>
            loaded
          </span>
        ) : null}
        <span className="composer-spacer" />
        <span className={`fit-badge fit-${model.fit}`} title={fitTooltip(model, limitBytes)}>
          {FIT_TEXT[model.fit]}
        </span>
      </div>
      <div className="model-meta">
        {facts ? <span>{facts}</span> : null}
        <span>disk {formatBytes(model.size_bytes)}</span>
        <span title={fitTooltip(model, limitBytes)}>
          ≈ {formatBytes(model.memory.total_bytes)} at {formatContext(model.num_ctx)} ctx
          {model.memory.kv_source === "estimate" ? " (rough)" : ""}
        </span>
        {model.max_context ? <span>max {formatContext(model.max_context)}</span> : null}
      </div>
      {confirming ? (
        <div className="model-confirm" role="alert">
          <span>
            Delete <strong>{model.name}</strong> from disk? Frees {formatBytes(model.size_bytes)}.
          </span>
          <Button disabled={busy} onClick={() => setConfirming(false)} variant="ghost">
            Cancel
          </Button>
          <Button
            disabled={busy}
            onClick={() => void onDelete(model).finally(() => setConfirming(false))}
            variant="danger"
          >
            Delete
          </Button>
        </div>
      ) : (
        <div className="model-actions">
          {model.loaded ? (
            <Button disabled={busy} onClick={() => void onUnload(model)} variant="ghost">
              Unload
            </Button>
          ) : null}
          <Button disabled={busy} onClick={() => setConfirming(true)} variant="ghost">
            Delete…
          </Button>
        </div>
      )}
    </li>
  );
}

function PullProgress({ pull, onCancel }: { pull: PullState; onCancel: () => void }) {
  return (
    <div className={`pull-progress ${pull.phase}`}>
      <div className="pull-line">
        <StatusIcon status={pull.phase === "done" ? "done" : pull.phase === "error" ? "error" : "running"} />
        <span className="model-name">{pull.model}</span>
        <span className="pull-status">
          {pull.phase === "error" ? pull.error : pull.status}
          {pull.total > 0 && pull.phase === "running"
            ? ` · ${formatBytes(pull.completed)} / ${formatBytes(pull.total)}`
            : ""}
        </span>
        <span className="composer-spacer" />
        {pull.phase === "running" ? (
          <Button onClick={onCancel} variant="ghost">
            Cancel
          </Button>
        ) : null}
      </div>
      {pull.phase === "running" ? (
        <div className="pull-bar" aria-valuenow={pull.percent ?? undefined} role="progressbar">
          <div style={{ width: `${pull.percent ?? 0}%` }} />
        </div>
      ) : null}
    </div>
  );
}

/** Installed local models: fit, download, delete (``/models/*``). */
export function ModelsDialog({
  base,
  onClose,
  onChanged,
}: {
  base: string;
  onClose: () => void;
  /** Installed models changed (refresh the model picker). */
  onChanged?: () => void;
}) {
  const [inv, setInv] = useState<ModelsInventory | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [ctx, setCtx] = useState<number>(0);
  const [tag, setTag] = useState("");
  const [pull, setPull] = useState<PullState | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const attempt = useRef(0);

  const load = useCallback(() => {
    const n = ++attempt.current;
    setError(null);
    void fetchLocalModels(base, ctx || null)
      .then((r) => {
        if (n === attempt.current) setInv(r);
      })
      .catch((e: unknown) => {
        if (n === attempt.current) setError(errorText(e));
      });
  }, [base, ctx]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(
    () => () => {
      attempt.current += 1;
      abortRef.current?.abort();
    },
    [],
  );

  const startPull = async (event: FormEvent) => {
    event.preventDefault();
    const name = tag.trim();
    if (!name || pull?.phase === "running") return;
    setActionError(null);
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const final = await pullModel(base, name, setPull, controller.signal);
      if (final.phase === "done") {
        setTag("");
        onChanged?.();
      }
    } catch (e) {
      if (e instanceof ModelsApiError && e.code === "disk_space") {
        // Refused before anything was downloaded.
        setPull(null);
        setActionError(e.message);
      } else {
        const message = controller.signal.aborted ? "cancelled" : errorText(e);
        setPull((cur) => ({ ...(cur ?? initialPull(name)), phase: "error", error: message }));
      }
    } finally {
      abortRef.current = null;
      load();
    }
  };

  const runAction = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    setActionError(null);
    try {
      await fn();
      onChanged?.();
    } catch (e) {
      setActionError(errorText(e));
    } finally {
      setBusy(false);
      load();
    }
  };

  const limitBytes = inv?.memory_limit.bytes ?? 0;
  const pulling = pull?.phase === "running";

  return (
    <Modal className="models-dialog" onClose={onClose} title="Models" width={720}>
      <p className="modal-hint">
        Local Ollama models. The memory estimate is weights + KV cache at the context below + 1 GB,
        against the GPU memory limit (<code>iogpu.wired_limit_mb</code>, or 75% of RAM).
      </p>
      {inv ? <DiskLine inv={inv} /> : null}
      {inv?.disk.low ? (
        <div className="models-warning" role="alert">
          Only {formatBytes(inv.disk.free_bytes)} free on the models disk. Delete models you don't use
          before downloading more — downloads are refused when less than{" "}
          {formatBytes(inv.disk.min_free_after_pull_bytes)} would remain.
        </div>
      ) : null}
      <form className="models-pull" onSubmit={(e) => void startPull(e)}>
        <input
          aria-label="Model tag to download"
          className="models-input"
          disabled={pulling}
          onChange={(e) => setTag(e.target.value)}
          placeholder="Model tag, e.g. qwen2.5-coder:1.5b-base"
          spellCheck={false}
          value={tag}
        />
        <Button disabled={pulling || !tag.trim()} type="submit" variant="primary">
          Download
        </Button>
      </form>
      {pull ? <PullProgress onCancel={() => abortRef.current?.abort()} pull={pull} /> : null}
      {actionError ? <div className="modal-error models-action-error">{actionError}</div> : null}
      <div className="models-toolbar">
        <label className="models-ctx">
          Context
          <select onChange={(e) => setCtx(Number(e.target.value))} value={ctx}>
            {CONTEXT_CHOICES.map((c) => (
              <option key={c} value={c}>
                {c === 0 ? "as configured" : formatContext(c)}
              </option>
            ))}
          </select>
        </label>
        <span className="composer-spacer" />
        <Button onClick={load} variant="ghost">
          Refresh
        </Button>
      </div>
      {error ? <div className="modal-error">Couldn't load models: {error}</div> : null}
      {inv && !inv.ollama.ok ? (
        <div className="modal-error">Ollama is not reachable at {inv.ollama.url}. {inv.ollama.error}</div>
      ) : null}
      {inv === null && !error ? <div className="modal-hint">Loading…</div> : null}
      {inv && inv.ollama.ok && inv.models.length === 0 ? (
        <div className="modal-hint">No models installed yet.</div>
      ) : null}
      {inv && inv.models.length > 0 ? (
        <ul className="models-list">
          {inv.models.map((m) => (
            <ModelRow
              busy={busy || pulling}
              key={m.name}
              limitBytes={limitBytes}
              model={m}
              onDelete={(model) => runAction(() => deleteModel(base, model.name))}
              onUnload={(model) => runAction(() => unloadModel(base, model.name))}
            />
          ))}
        </ul>
      ) : null}
      <div className="modal-actions">
        <Button data-autofocus onClick={onClose} variant="primary">
          Close
        </Button>
      </div>
    </Modal>
  );
}
