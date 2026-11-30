type Field = { name: string; text: string; isString?: boolean };

function literalBody(body: string, delimiter: string, minPrefix = 1): string {
  // Do not display half of a closing delimiter between two token events.
  for (let n = Math.min(body.length, delimiter.length - 1); n >= minPrefix; n--) {
    if (body.endsWith(delimiter.slice(0, n))) return body.slice(0, -n);
  }
  return body;
}

function qwenFields(args: string): Field[] {
  const fields: Field[] = [];
  const headers = /<parameter=([^>\s]+)>/g;
  const close = /(?:^|\r?\n)<\/parameter>/g;
  for (let header; (header = headers.exec(args));) {
    const start = headers.lastIndex;
    close.lastIndex = start;
    const end = close.exec(args);
    const body = args.slice(start, end?.index).replace(/^\r?\n/, "");
    fields.push({
      name: header[1],
      text: end ? body : literalBody(body, "\n</parameter>", 2),
      isString: true,
    });
    if (!end) break;
    headers.lastIndex = close.lastIndex;
  }
  return fields;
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
    const encoded = /^"((?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[\da-fA-F]{4}))*)/.exec(value)![1];
    const text: string = JSON.parse('"' + encoded + '"');
    return { name, text: text.replace(/[\uD800-\uDBFF]$/, ""), isString: true };
  }
  return { name, text: value };
}

function objectFields(args: string): Field[] {
  const gemma = /^\{\s*[\w.-]+\s*:/.test(args);
  // Split members only at the outermost level, skipping entire strings (even open ones).
  const tokens = gemma ? /<\|"\|>[\s\S]*?(?:<\|"\|>|$)|[{}[\],]/g : /"(?:[^"\\]|\\[\s\S])*"?|[{}[\],]/g;
  const fields: Field[] = [];
  let depth = 0;
  let start = 1;
  for (const { 0: token, index } of args.matchAll(tokens)) {
    if (depth === 1 && (token === "," || token === "}")) {
      fields.push(objectField(args.slice(start, index), gemma));
      if (token === "}") return fields;
      start = index + 1;
    }
    if (token === "{" || token === "[") depth++;
    if (token === "}" || token === "]") depth--;
  }
  fields.push(objectField(args.slice(start), gemma));
  return fields;
}

function argumentFields(args: string): Field[] {
  const input = args.trimStart();
  if (input.startsWith("{")) return objectFields(input);
  if (input.startsWith("<")) return qwenFields(input);
  return [];
}

function sourceField(tool: string, fields: Field[]) {
  const shell = tool === "bash" || tool === "shell";
  const source = fields.find(({ name, isString }) => isString && (
    (shell && (name === "command" || name === "cmd")) ||
    (tool === "write_file" && name === "content") ||
    (tool === "edit_file" && name === "new_text")
  ));
  return source ?? (tool === "bash" ? fields.find(f => f.name === "query" && f.isString) : undefined);
}

export function fileToolPreview(tool: string, args: string): string | null {
  return sourceField(tool, argumentFields(args))?.text ?? null;
}

/** A display-only projection of the provider bytes received so far. */
export function toolArgumentPreview(tool: string, args: string): { text: string; label: string } {
  const fields = argumentFields(args);
  const source = sourceField(tool, fields);
  if (source) {
    const label = tool === "bash" || tool === "shell" ? "Команда оболочки" : "Код, который генерирует модель";
    return { text: source.text, label };
  }
  const text = fields.some(field => field.name)
    ? fields.map(field => field.name ? field.name + ": " + field.text : field.text).join("\n")
    : args;
  return { text, label: "Аргументы инструмента" };
}
