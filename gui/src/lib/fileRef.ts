const KNOWN_EXTENSIONS = new Set(
  (
    "ts tsx js jsx mjs cjs json jsonc md mdx txt rst py pyi ipynb rs go java kt kts swift m mm c h cc " +
    "cpp cxx hpp hh cs fs rb php pl lua r jl dart scala sc ex exs erl hrl hs ml mli nim zig v sv " +
    "html htm css scss sass less vue svelte astro xml svg csv tsv toml yaml yml ini cfg conf env " +
    "sh bash zsh fish ps1 bat sql graphql proto gradle cmake mk lock tex bib pdf log diff patch"
  ).split(" "),
);
const FILE_NAMES = new Set(["Makefile", "Dockerfile", "Gemfile", "Rakefile", "Procfile", "LICENSE"]);

export type FileRef = { path: string; line?: number };

/** Recognise a file reference in a short text (inline code, link href,
 *  tool argument). Returns null for URLs, prose and other non-paths. */
export function parseFileRef(raw: string): FileRef | null {
  let text = raw.trim();
  if (!text || text.length > 400 || /\s/.test(text)) return null;
  const fromFileUrl = text.startsWith("file://");
  if (fromFileUrl) {
    try {
      text = decodeURIComponent(text.slice("file://".length));
    } catch {
      return null;
    }
  } else if (/^[a-z][a-z0-9+.-]*:\/\//i.test(text) || text.startsWith("mailto:")) {
    return null;
  }
  let line: number | undefined;
  const hash = /#L(\d+)(?:-L?\d+)?$/.exec(text);
  if (hash) {
    line = Number(hash[1]);
    text = text.slice(0, hash.index);
  } else {
    const colon = /:(\d+)(?::\d+)?$/.exec(text);
    if (colon) {
      line = Number(colon[1]);
      text = text.slice(0, colon.index);
    }
  }
  if (!text || text.endsWith("/")) return null;
  // file:// URLs are explicit, so their (decoded) paths may contain spaces.
  const allowed = fromFileUrl ? /^[^\0<>"|?*\n]+$/ : /^[\w.~/\\@+-][\w.~/\\@+,=-]*$/;
  if (!allowed.test(text)) return null;
  const name = text.split(/[\\/]/).pop() ?? "";
  if (!name || name === "." || name === "..") return null;
  const dot = name.lastIndexOf(".");
  const ext = dot > 0 ? name.slice(dot + 1).toLowerCase() : "";
  const hasDir = /[\\/]/.test(text);
  const known = KNOWN_EXTENSIONS.has(ext) || FILE_NAMES.has(name);
  const plausibleExt = /^[a-z][a-z0-9]{0,7}$/.test(ext);
  if (!(known || (hasDir && plausibleExt) || (line !== undefined && plausibleExt))) return null;
  return line !== undefined && line > 0 ? { path: text, line } : { path: text };
}
