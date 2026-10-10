import { useEffect, useState } from "react";
import { fetchLocalModels, formatBytes, type DiskStatus } from "../lib/localModels";
import "./devux.css";

const CHECK_EVERY_MS = 15 * 60 * 1000;

/**
 * Slim warning above the chat when the models disk has less than 30 GB
 * free (a download once filled it overnight). Re-checked every 15 min and
 * whenever ``refreshKey`` changes (e.g. the Models dialog closed).
 */
export function LowDiskNotice({
  base,
  disabled,
  refreshKey,
  onManage,
}: {
  base: string;
  disabled?: boolean;
  refreshKey?: unknown;
  onManage: () => void;
}) {
  const [disk, setDisk] = useState<DiskStatus | null>(null);
  const [dismissed, setDismissed] = useState(false);

  useEffect(() => {
    if (disabled) return;
    let cancelled = false;
    const check = () =>
      void fetchLocalModels(base)
        .then((inv) => {
          if (!cancelled) setDisk(inv.disk);
        })
        .catch(() => undefined);
    check();
    const timer = window.setInterval(check, CHECK_EVERY_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [base, disabled, refreshKey]);

  if (disabled || dismissed || !disk?.low) return null;
  return (
    <div className="low-disk-notice" role="status">
      <span>
        Low disk space: {formatBytes(disk.free_bytes)} free on the models disk. Model downloads stop
        when less than {formatBytes(disk.min_free_after_pull_bytes)} would remain.
      </span>
      <button onClick={onManage} type="button">
        Manage models
      </button>
      <button aria-label="Dismiss" className="icon-button small" onClick={() => setDismissed(true)} type="button">
        ✕
      </button>
    </div>
  );
}
