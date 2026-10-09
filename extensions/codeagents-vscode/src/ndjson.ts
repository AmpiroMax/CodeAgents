/**
 * Incremental NDJSON (newline-delimited JSON) reader.
 *
 * Network chunks do not respect line boundaries — nor UTF-8 character
 * boundaries — so the reader keeps the unfinished tail of the previous chunk
 * and decodes bytes with a streaming decoder. Pure: no vscode, no I/O.
 */
import { StringDecoder } from "string_decoder";

export interface NdjsonParseError {
    line: string;
    error: Error;
}

export class NdjsonReader {
    private readonly decoder = new StringDecoder("utf8");
    private buffer = "";

    /**
     * @param onError called for every non-empty line that is not valid JSON.
     *        Bad lines are skipped; the stream keeps going.
     * @param maxLineLength guard against a peer that never sends a newline.
     */
    constructor(
        private readonly onError?: (err: NdjsonParseError) => void,
        private readonly maxLineLength = 8 * 1024 * 1024
    ) {}

    /** Feed a chunk; returns every complete JSON value it finished. */
    push(chunk: Buffer | Uint8Array | string): unknown[] {
        this.buffer +=
            typeof chunk === "string" ? chunk : this.decoder.write(Buffer.from(chunk));
        const out: unknown[] = [];
        let start = 0;
        let nl = this.buffer.indexOf("\n", start);
        while (nl !== -1) {
            this.parseLine(this.buffer.slice(start, nl), out);
            start = nl + 1;
            nl = this.buffer.indexOf("\n", start);
        }
        this.buffer = start === 0 ? this.buffer : this.buffer.slice(start);
        if (this.buffer.length > this.maxLineLength) {
            this.onError?.({
                line: this.buffer.slice(0, 200),
                error: new Error(`NDJSON line exceeds ${this.maxLineLength} chars; dropped`),
            });
            this.buffer = "";
        }
        return out;
    }

    /** Call at end of stream: parses a final line that had no trailing newline. */
    flush(): unknown[] {
        this.buffer += this.decoder.end();
        const out: unknown[] = [];
        const rest = this.buffer;
        this.buffer = "";
        this.parseLine(rest, out);
        return out;
    }

    /** Characters buffered but not yet terminated by a newline. */
    get pending(): number {
        return this.buffer.length;
    }

    private parseLine(raw: string, out: unknown[]): void {
        const line = raw.endsWith("\r") ? raw.slice(0, -1) : raw;
        if (line.trim() === "") {
            return;
        }
        try {
            out.push(JSON.parse(line));
        } catch (err) {
            this.onError?.({
                line,
                error: err instanceof Error ? err : new Error(String(err)),
            });
        }
    }
}
