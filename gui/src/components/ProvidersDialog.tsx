import { useCallback, useEffect, useRef, useState } from "react";
import { Button, StatusIcon } from "../design-system/primitives";
import { cloudTooltip, providerHost, type ProviderInfo } from "../lib/models";
import type { SessionsApi } from "../lib/sessionsApi";
import { Modal } from "./Modal";

function keyStatus(p: ProviderInfo): { text: string; warn: boolean } {
  if (p.auth_scheme === "none") return { text: "no key needed", warn: false };
  const source = p.key_source && p.key_source !== "none" ? ` (${p.key_source})` : "";
  if (p.has_key) return { text: `key set${source}`, warn: false };
  // Local runtimes usually don't need one; a cloud API does.
  return { text: `no key${source}`, warn: p.locality === "cloud" };
}

function HealthCell({ provider, checking }: { provider: ProviderInfo; checking: boolean }) {
  if (provider.healthy === undefined) {
    return (
      <span className="provider-health muted">
        <StatusIcon status={checking ? "running" : "muted"} /> {checking ? "checking…" : "not checked"}
      </span>
    );
  }
  if (provider.healthy) {
    return (
      <span className="provider-health ok">
        <StatusIcon status="done" /> reachable
      </span>
    );
  }
  return (
    <span className="provider-health bad" title={provider.error}>
      <StatusIcon status="error" /> unreachable
    </span>
  );
}

/** Read-only list of the configured inference providers (``GET /providers?health=1``). */
export function ProvidersDialog({ api, onClose }: { api: SessionsApi; onClose: () => void }) {
  const [rows, setRows] = useState<ProviderInfo[] | null>(null);
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const attempt = useRef(0);

  const load = useCallback(() => {
    const n = ++attempt.current;
    setError(null);
    setChecking(true);
    // Fast list first, then the probed one (each provider lists its models).
    void api
      .listProviders(false)
      .then((r) => {
        if (n === attempt.current) setRows((cur) => cur ?? r);
      })
      .catch(() => undefined);
    void api
      .listProviders(true)
      .then((r) => {
        if (n === attempt.current) setRows(r);
      })
      .catch((e: unknown) => {
        if (n === attempt.current) setError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (n === attempt.current) setChecking(false);
      });
  }, [api]);

  useEffect(() => {
    load();
    return () => {
      attempt.current += 1;
    };
  }, [load]);

  return (
    <Modal className="providers-dialog" onClose={onClose} title="Providers" width={680}>
      <p className="modal-hint">
        Where each model runs. Read-only — providers are configured in <code>config/models.toml</code>{" "}
        (presets: <code>config/providers.example.toml</code>).
      </p>
      {error ? <div className="modal-error">Couldn't load providers: {error}</div> : null}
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
                {p.healthy === false && p.error ? <div className="provider-error">{p.error}</div> : null}
              </li>
            );
          })}
        </ul>
      ) : null}
      <div className="modal-actions">
        <Button disabled={checking} onClick={load}>
          {checking ? "Checking…" : "Check again"}
        </Button>
        <Button data-autofocus onClick={onClose} variant="primary">
          Close
        </Button>
      </div>
    </Modal>
  );
}
