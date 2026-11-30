export function reconnectDelay(attempt: number): number {
  const n = Math.max(0, Math.floor(attempt));
  return Math.min(5000, 250 * 2 ** Math.min(n, 10));
}

export function abortableSleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) {
      resolve();
      return;
    }
    const handle = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(handle);
      resolve();
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

/** Follow a live feed until the last consumer leaves, including after a clean EOF. */
export async function followStream<T>(
  open: (signal: AbortSignal) => AsyncIterable<T>, signal: AbortSignal,
  onRow: (row: T, first: boolean) => void, onDisconnect?: () => void, minDelay = 500,
): Promise<void> {
  let failures = 0;
  while (!signal.aborted) {
    let first = true;
    try {
      for await (const row of open(signal)) {
        if (signal.aborted) return;
        failures = 0;
        onRow(row, first);
        first = false;
      }
    } catch {
      // Refused connections and dropped streams both reconnect.
    }
    if (signal.aborted) return;
    onDisconnect?.();
    await abortableSleep(Math.max(minDelay, reconnectDelay(++failures)), signal);
  }
}
