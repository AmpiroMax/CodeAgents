/** NDJSON lines from ``POST /chat/stream`` (same wire format as the Rust TUI). */

export type StreamRow = { type: string } & Record<string, unknown>;

export function parseNdjsonLine(line: string): StreamRow | null {
  const t = line.trim();
  if (!t) {
    return null;
  }
  try {
    return JSON.parse(t) as StreamRow;
  } catch {
    return null;
  }
}

/**
 * Incrementally decode newline-delimited JSON from a fetch body.
 * Handles chunks that split mid-line.
 */
export function readNdjsonStream(body: ReadableStream<Uint8Array> | null): AsyncGenerator<StreamRow>;
export function readNdjsonStream<T>(
  body: ReadableStream<Uint8Array> | null,
  options: { parse: (line: string) => T | undefined; completeLinesOnly?: boolean },
): AsyncGenerator<T>;
export async function* readNdjsonStream<T>(
  body: ReadableStream<Uint8Array> | null,
  options?: { parse: (line: string) => T | undefined; completeLinesOnly?: boolean },
): AsyncGenerator<T | StreamRow> {
  if (!body) return;

  const parse = options?.parse ?? parseStreamRow;
  const decoder = new TextDecoder();
  const reader = body.getReader();
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newline: number;
      while ((newline = buffer.indexOf("\n")) >= 0) {
        const row = parse(buffer.slice(0, newline));
        buffer = buffer.slice(newline + 1);
        if (row !== undefined) yield row;
      }
    }
  } finally {
    reader.releaseLock();
  }
  if (!options?.completeLinesOnly && buffer) {
    const row = parse(buffer);
    if (row !== undefined) yield row;
  }
}

function parseStreamRow(line: string): StreamRow | undefined {
  return parseNdjsonLine(line) || undefined;
}
