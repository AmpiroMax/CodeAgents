import { useCallback, useEffect, useRef, useState } from "react";
import { Button, StatusIcon } from "../design-system/primitives";
import { cloudTooltip, providerHost, type ProviderInfo } from "../lib/models";
import type { SessionsApi } from "../lib/sessionsApi";
import { DialogFooter, errorText } from "./DialogActions";
import { Modal } from "./Modal";

function keyStatus(p: ProviderInfo): { text: string; warn: boolean } {
  if (p.auth_scheme === "none") return { text: "no key needed", warn: false };
  const source = p.key_source && p.key_source !== "none" ? ` (${p.key_source})` : "";
  // Local runtimes usually don't need one; a cloud API does.
  return { text: `${p.has_key ? "key set" : "no key"}${source}`, warn: !p.has_key && p.locality === "cloud" };
}

function HealthCell({ provider, checking }: { provider: ProviderInfo; checking: boolean }) {
  const [tone, status, text] = provider.healthy === undefined
    ? ["muted", checking ? "running" : "muted", checking ? "checking…" : "not checked"] as const
    : provider.healthy
      ? ["ok", "done", "reachable"] as const
      : ["bad", "error", "unreachable"] as const;
  return (
    <span className={`provider-health ${tone}`} title={tone === "bad" ? provider.error : undefined}>
      <StatusIcon status={status} /> {text}
    </span>
  );
}

type ModelAction = { kind: "start" | "stop"; model: string };

export function ModelControls({ provider, pending, onAction }: {
  provider: ProviderInfo;
  pending: ModelAction | null;
  onAction: (action: ModelAction) => void;
}) {
  return provider.models.map((model) => {
    const active = provider.activeModel === model;
    const blockedBy = !active && provider.activeModel;
    const label = active ? `Stop ${model}` : `Start ${model}`;
    return (
      <Button
        key={model}
        disabled={pending !== null || !!blockedBy}
        title={blockedBy ? `Stop ${blockedBy} first` : label}
        onClick={() => onAction({ kind: active ? "stop" : "start", model })}
      >
        {pending?.model === model ? (pending.kind === "stop" ? "Stopping…" : "Starting…") : label}
      </Button>
    );
  });
}

/** Provider health and controls for app-managed local models. */
export function ProvidersDialog({ api, onClose }: { api: SessionsApi; onClose: () => void }) {
  const [rows, setRows] = useState<ProviderInfo[] | null>(null);
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const attempt = useRef(0);
  const [pending, setPending] = useState<ModelAction | null>(null);

  const load = useCallback(() => {
    const n = ++attempt.current;
    setError(null);
    setChecking(true);
    // Fast list first, then the probed one (each provider lists its models).
    let probed = false;
    const fast = api
      .listProviders(false)
      .then((r) => {
        if (n === attempt.current && !probed) setRows(r);
      })
      .catch(() => undefined);
    const health = api
      .listProviders(true)
      .then((r) => {
        probed = true;
        if (n === attempt.current) setRows(r);
      })
      .catch((e: unknown) => {
        if (n === attempt.current) setError(errorText(e));
      })
      .finally(() => {
        if (n === attempt.current) setChecking(false);
      });
    return Promise.all([fast, health]);
  }, [api]);

  useEffect(() => {
    load();
    return () => {
      attempt.current += 1;
    };
  }, [load]);

  async function changeModel(action: ModelAction) {
    const n = attempt.current;
    let failure: string | undefined;
    setError(null);
    setPending(action);
    try {
      if (action.kind === "stop") await api.stopLocalModel(action.model);
      else await api.startLocalModel(action.model);
    } catch (e) {
      failure = errorText(e);
    }
    if (n !== attempt.current) return;
    // Another window may have changed the active profile even on a failed POST.
    await load();
    if (failure) setError(failure);
    setPending(null);
  }

  return (
    <Modal className="providers-dialog" onClose={onClose} title="Providers" width={680}>
      <p className="modal-hint">
        Configure endpoints in <code>config/models.toml</code>{" "}
        (presets: <code>config/providers.example.toml</code>).
      </p>
      {error ? <div className="modal-error">{error}</div> : null}
      {rows === null && !error ? <div className="modal-hint">Loading…</div> : null}
      {rows && rows.length === 0 ? <div className="modal-hint">No providers configured.</div> : null}
      {rows && rows.length > 0 ? (
        <ul className="providers-list">
          {rows.map((p) => {
            const host = providerHost(p.base_url);
            const key = keyStatus(p);
            return (
              <li className="provider-row" key={p.id}>
                <div className="provider-head">
                  <span className="provider-id">{p.id}</span>
                  {p.default ? <span className="provider-tag">default</span> : null}
                  {p.embeddings ? <span className="provider-tag">embeddings</span> : null}
                  <span
                    className={`locality-tag ${p.locality}`}
                    title={p.locality === "cloud" ? cloudTooltip(host) : "Runs on this machine / network"}
                  >
                    {p.locality}
                  </span>
                  <span className="composer-spacer" />
                  <HealthCell checking={checking} provider={p} />
                </div>
                <div className="provider-meta">
                  <span>{p.kind}</span>
                  <span className="provider-url">{p.base_url}</span>
                  <span className={key.warn ? "provider-key warn" : "provider-key"}>{key.text}</span>
                </div>
                {p.models.length > 0 ? (
                  <div className="provider-models">models: {p.models.join(", ")}</div>
                ) : null}
                {p.canStartLocal && <ModelControls provider={p} pending={pending} onAction={changeModel} />}
                {p.healthy === false && p.error ? <div className="provider-error">{p.error}</div> : null}
              </li>
            );
          })}
        </ul>
      ) : null}
      <DialogFooter onClose={onClose}>
        <Button disabled={checking || pending !== null} onClick={load}>
          {checking ? "Checking…" : "Check again"}
        </Button>
      </DialogFooter>
    </Modal>
  );
}
