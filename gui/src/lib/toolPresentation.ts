export type DiffSummary = {
  title: string;
  added: number;
  removed: number;
  preview: string[];
  /** ``pending_edit_id`` of an ``edit_file`` result: the card can be accepted/rejected. */
  editId?: string;
  /** The edited file, when the tool reported it. */
  path?: string;
};

export const FILE_WRITE_TOOLS = new Set(["write_file", "edit_file", "create_file"]);

export function fileWriteResult(name: string, output: string): { path?: string; needsTarget?: boolean } | null {
  if (!FILE_WRITE_TOOLS.has(name)) return null;
  const result = parseToolObject(output);
  if (result?.status === "target_selection_required") return { needsTarget: true };
  if (typeof result?.resolved_path === "string") return { path: result.resolved_path };
  if (typeof result?.path === "string" && ["created", "overwritten", "edited"].includes(String(result.status))) {
    return { path: result.path };
  }
  if (result) return null;
  const path = toolJsonDiff(output, null)?.path;
  return path ? { path } : null;
}

/** Only object-shaped tool output has structured result fields. */
export function parseToolObject(output: string): Record<string, unknown> | null {
  const text = output.trim();
  if (!text.startsWith("{")) return null;
  try {
    return JSON.parse(text) as Record<string, unknown>;
  } catch {
    return null;
  }
}

export function looksLikeToolError(output: string, result = parseToolObject(output)): boolean {
  if (typeof result?.error === "string" && result.error) return true;
  const status = result?.status;
  return typeof status === "string" && (status === "failed" || status.startsWith("error") || status.startsWith("rejected"));
}

/** Prefer the command, path or query when summarizing arguments on a tool card. */
export function summarizeToolArgs(name: string, args: string): string {
  const raw = (args || "").trim();
  if (!raw) {
    return "";
  }
  const parsed = parseToolObject(raw);
  if (!parsed) {
    return raw.replace(/\s+/g, " ").slice(0, 120);
  }
  for (const key of ["command", "cmd", "path", "file", "filename", "query", "pattern", "url"]) {
    const value = parsed[key];
    if (typeof value === "string" && value.trim()) {
      return value.trim().slice(0, 160);
    }
  }
  const first = Object.entries(parsed)[0];
  if (first) {
    const [key, value] = first;
    const text = typeof value === "string" ? value : JSON.stringify(value);
    return `${key}: ${text}`.slice(0, 160);
  }
  return name;
}

/** A JSON string literal's body (possibly cut off by truncation) → text. */
function decodeJsonStringBody(body: string): string {
  // Drop a dangling escape left by a cut, e.g. ``…\`` or ``…\u12``.
  const safe = body.replace(/\\(u[0-9a-fA-F]{0,3})?$/, "");
  try {
    return JSON.parse(`"${safe}"`) as string;
  } catch {
    return safe.replace(/\\n/g, "\n").replace(/\\"/g, '"').replace(/\\\\/g, "\\");
  }
}

/**
 * ``edit_file`` results are JSON (``{"status", "path", "pending_edit_id",
 * "diff", …}``), so the diff's newlines are escaped. Read the fields out —
 * also from a result truncated in the middle (then not valid JSON).
 */
export function toolJsonDiff(
  output: string, parsed = parseToolObject(output),
): { diff: string; editId?: string; path?: string } | null {
  const text = output.trimStart();
  if (!text.startsWith("{") || !text.includes('"diff"')) return null;
  if (parsed) {
    if (typeof parsed.diff !== "string") return null;
    const path = typeof parsed.resolved_path === "string" ? parsed.resolved_path : parsed.path;
    return {
      diff: parsed.diff,
      ...(typeof parsed.pending_edit_id === "string" ? { editId: parsed.pending_edit_id } : {}),
      ...(typeof path === "string" ? { path } : {}),
    };
  }
  const diff = /"diff":\s*"((?:[^"\\]|\\.)*)/.exec(text);
  if (!diff) return null;
  const id = /"pending_edit_id":\s*"([0-9a-f]{8,32})"/.exec(text);
  const head = text.slice(0, diff.index);
  const path = /"resolved_path":\s*"((?:[^"\\]|\\.)*)"/.exec(head)
    ?? /"path":\s*"((?:[^"\\]|\\.)*)"/.exec(head);
  return {
    diff: decodeJsonStringBody(diff[1] ?? ""),
    ...(id ? { editId: id[1] } : {}),
    ...(path ? { path: decodeJsonStringBody(path[1] ?? "") } : {}),
  };
}

export function extractDiffSummary(name: string, output: string, parsed = parseToolObject(output)): DiffSummary | undefined {
  const fromJson = toolJsonDiff(output, parsed);
  const text = fromJson ? fromJson.diff : output;
  const lower = `${name} ${text.slice(0, 200)}`.toLowerCase();
  if (
    !lower.includes("diff") &&
    !lower.includes("patch") &&
    !lower.includes("edit") &&
    !/^\s*(---|\+\+\+|@@)/m.test(text)
  ) {
    return undefined;
  }
  const preview: string[] = [];
  let added = 0;
  let removed = 0;
  for (const line of text.split(/\r?\n/)) {
    if (!/^(---|\+\+\+|@@|[-+][^-+])/.test(line)) continue;
    if (preview.length < 80) preview.push(line);
    if (line.startsWith("+") && !line.startsWith("+++")) added++;
    if (line.startsWith("-") && !line.startsWith("---")) removed++;
  }
  if (!preview.length) return undefined;
  return {
    title: name, added, removed, preview,
    ...(fromJson?.editId ? { editId: fromJson.editId } : {}),
    ...(fromJson?.path ? { path: fromJson.path } : {}),
  };
}
