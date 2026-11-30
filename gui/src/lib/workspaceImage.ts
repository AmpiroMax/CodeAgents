import type { Link, Image, PhrasingContent, Root, Text } from "mdast";

export type FetchWorkspaceImage = (path: string, signal: AbortSignal) => Promise<Blob>;

export function workspaceImagePath(url: string, requireExtension = true): string | null {
  if (!url || /[?#]/.test(url)) return null;
  let path: string;
  try {
    path = decodeURIComponent(url);
  } catch {
    return null;
  }
  if (
    !path.trim() || /^(?:[a-z][a-z0-9+.-]*:|[/\\]{2})/i.test(path.trimStart()) ||
    /[\x00-\x1f\x7f\\]/.test(path) || path.endsWith("/")
  ) return null;
  return !requireExtension || /\.(?:png|jpe?g|gif|webp)$/i.test(path) ? path : null;
}

// CommonMark accepts spaces in angle-bracket destinations. Also accept bare
// workspace paths with spaces when the parser left the whole expression as text.
export function remarkWorkspaceImageSpaces() {
  return (tree: Root, file: { value: unknown }) => {
    const source = String(file.value);
    function visit(parent: { type?: string; children?: unknown[] }) {
      if (!parent.children || parent.type === "link" || parent.type === "linkReference") return;
      parent.children = parent.children.flatMap((child) => {
        const node = child as Text;
        if (node.type !== "text") {
          visit(child as Parameters<typeof visit>[0]);
          return [child];
        }
        const { start, end } = node.position ?? {};
        if (start?.offset === undefined || end?.offset === undefined ||
            source.slice(start.offset, end.offset) !== node.value) return [node];

        const parts: PhrasingContent[] = [];
        let offset = 0;
        for (const match of node.value.matchAll(/(!?)\[([^\[\]\n]*)\]\(([^()<>\n]+)\)/g)) {
          const [, marker, label, url] = match;
          const path = url.trim();
          if (!path.includes(" ") || !workspaceImagePath(path, !marker) || /\s["']/.test(path)) continue;
          if (offset < match.index) parts.push({ type: "text", value: node.value.slice(offset, match.index) });
          const destination = path.replace(/ /g, "%20");
          const element: Link | Image = marker
            ? { type: "image", alt: label, url: destination }
            : { type: "link", children: [{ type: "text", value: label }], url: destination };
          parts.push(element);
          offset = match.index + match[0].length;
        }
        if (!parts.length) return [node];
        if (offset < node.value.length) parts.push({ type: "text", value: node.value.slice(offset) });
        return parts;
      });
    }
    visit(tree);
  };
}
