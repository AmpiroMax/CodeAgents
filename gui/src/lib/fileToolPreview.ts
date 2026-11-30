type Field = { name: string; text: string; isString?: boolean };

function literalBody(body: string, delimiter: string, minPrefix = 1): string {
  // Do not display half of a closing delimiter between two token events.
  for (let n = Math.min(body.length, delimiter.length - 1); n >= minPrefix; n--) {
    if (body.endsWith(delimiter.slice(0, n))) return body.slice(0, -n);
  }
  return body;
}

function* qwenFields(args: string): IterableIterator<Field> {
  const headers = /<parameter=([^>\s]+)>/g;
  const close = /(?:^|\r?\n)<\/parameter>/g;
  for (let header; (header = headers.exec(args));) {
    const start = headers.lastIndex;
    close.lastIndex = start;
    const end = close.exec(args);
    const body = args.slice(start, end?.index).replace(/^\r?\n/, "");
    yield {
      name: header[1],
      text: end ? body : literalBody(body, "\n</parameter>", 2),
      isString: true,
    };
    if (!end) return;
    headers.lastIndex = close.lastIndex;
  }
}

const gemmaQuote = '<|"|>';

function objectField(member: string, gemma: boolean): Field {
  const key = gemma ? /^\s*([\w.-]+)\s*:\s*/ : /^\s*"((?:[^"\\]|\\.)*)"\s*:\s*/;
  const match = key.exec(member);
  if (!match) return { name: "", text: member.trimStart() };
  const value = member.slice(match[0].length);
  const name = match[1];
  if (gemma && value.startsWith(gemmaQuote)) {
    const start = gemmaQuote.length;
    const end = value.indexOf(gemmaQuote, start);
    const text = end < 0 ? literalBody(value.slice(start), gemmaQuote) : value.slice(start, end);
    return { name, text, isString: true };
  }
  if (!gemma && value.startsWith('"')) {
    // Consume only complete JSON escapes, including when the chunk ends in a backslash.
    const encoded = /^"((?:[^"\\\x00-\x1f]+|\\(?:["\\/bfnrt]|u[\da-fA-F]{4}))*)/.exec(value)![1];
    const text: string = encoded.includes("\\") ? JSON.parse('"' + encoded + '"') : encoded;
    return { name, text: text.replace(/[\uD800-\uDBFF]$/, ""), isString: true };
  }
  return { name, text: value };
}

function* objectFields(args: string): IterableIterator<Field> {
  const gemma = /^\{\s*[\w.-]+\s*:/.test(args);
  // Split members only at the outermost level, skipping entire strings (even open ones).
  const tokens = gemma ? /<\|"\|>[\s\S]*?(?:<\|"\|>|$)|[{}[\],]/g : /"(?:[^"\\]+|\\[\s\S])*"?|[{}[\],]/g;
  let depth = 0;
  let start = 1;
  for (const { 0: token, index } of args.matchAll(tokens)) {
    if (depth === 1 && (token === "," || token === "}")) {
      yield objectField(args.slice(start, index), gemma);
      if (token === "}") return;
      start = index + 1;
    }
    if (token === "{" || token === "[") depth++;
    if (token === "}" || token === "]") depth--;
  }
  yield objectField(args.slice(start), gemma);
}

/** Primary fields win in wire order; Bash's query is only a fallback. */
function preview(tool: string, args: string, sourceOnly: boolean) {
  const shell = tool === "bash" || tool === "shell";
  const name = tool === "write_file" ? "content" : tool === "edit_file" ? "new_text" : null;
  if (sourceOnly && !shell && !name) return null;
  const input = args.trimStart();
  const fields = input.startsWith("{") ? objectFields(input) : input.startsWith("<") ? qwenFields(input) : [];
  const label = shell ? "Команда оболочки" : "Код, который генерирует модель";
  const lines: string[] = [];
  let named = false;
  let query: string | undefined;
  for (const field of fields) {
    if (field.isString && (field.name === name || (shell && (field.name === "command" || field.name === "cmd")))) {
      return { text: field.text, label };
    }
    if (tool === "bash" && field.isString && field.name === "query") query ??= field.text;
    if (!sourceOnly) {
      named ||= Boolean(field.name);
      lines.push(field.name ? field.name + ": " + field.text : field.text);
    }
  }
  if (query !== undefined) return { text: query, label };
  return sourceOnly ? null : { text: named ? lines.join("\n") : args, label: "Аргументы инструмента" };
}

export function fileToolPreview(tool: string, args: string): string | null {
  return preview(tool, args, true)?.text ?? null;
}

/** A display-only projection of the provider bytes received so far. */
export function toolArgumentPreview(tool: string, args: string): { text: string; label: string } {
  return preview(tool, args, false)!;
}
