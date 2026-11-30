"""``repo_map`` tool: a ranked, token-budgeted outline of the repository.

Aider-style repo map. Agent mode has no ``search_code`` and small local
models burn context on ``ls``/``grep`` loops; one ``repo_map`` call instead
returns the files that matter most together with their key definitions::

    Repo map (.): 2 of 57 files, most-referenced first.
    src/pkg/module.py:
    │class Foo(Base):
    │    def method(self, x: int) -> str
    │def helper(path: Path) -> None

How it works:

* **Definitions** — Python via :mod:`ast` (classes with bases, functions and
  methods with compact signatures). TS/JS, Rust and Go via line regexes plus
  a crude brace tracker that finds class/impl/trait members. No tree-sitter.
* **References** — identifier tokens in code (Python: ``ast`` names and
  attributes; others: tokens outside strings/comments), counted per file.
* **Ranking** — a file referencing a name defined in *another* file adds an
  edge referencer → definer (weight ``sqrt(count)``). PageRank over files,
  personalised toward ``focus``, orders the files; each file's rank is then
  shared among its definitions in proportion to how often other files
  reference them.
* **Budget** — binary search for the longest prefix of the ranked
  definitions whose rendering fits ``max_tokens`` (estimated as chars / 4).
* **Cache** — parsed definitions and reference counts stay in-process, keyed
  by (workspace root, relative path), and are reused while the file's
  ``mtime_ns`` and size are unchanged, so repeat calls only re-parse edits.
"""

from __future__ import annotations

import ast
import math
import os
import re
import stat
import threading
import warnings
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from codeagents.core.permissions import Permission
from codeagents.core.workspace import Workspace
from codeagents.tools._registry import ParamSpec, ToolRegistry, ToolSpec

DEFAULT_MAX_TOKENS = 1024
MIN_MAX_TOKENS = 256
MAX_MAX_TOKENS = 8192
# Bigger files are almost always generated (bundles, fixtures, lockfiles).
MAX_FILE_BYTES = 300_000
# Stop walking after this many source files so a huge repo stays fast.
MAX_FILES = 3000

_SIG_MAX_CHARS = 140
_DEFAULT_MAX_CHARS = 24
_CACHE_MAX_ENTRIES = 20_000
_PAGERANK_ITERATIONS = 20
_DAMPING = 0.85
# Share of the personalisation mass that goes to ``focus`` files.
_FOCUS_MASS = 0.9
_FOCUS_WEIGHT = 10.0
_DISTINCTIVE_WEIGHT = 10.0
_PRIVATE_WEIGHT = 0.1
# Names defined in more files than this (``Config``, ``handler``) are too
# ambiguous to say which file a reference points at.
_MAX_DEFINERS = 8
# Floor for a definition nobody references, relative to one reference.
_UNREFERENCED_WEIGHT = 0.5

_LANG_BY_SUFFIX: dict[str, str] = {
    ".py": "python",
    ".ts": "ts",
    ".tsx": "ts",
    ".js": "ts",
    ".jsx": "ts",
    ".mjs": "ts",
    ".cjs": "ts",
    ".rs": "rust",
    ".go": "go",
}

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Very common names would otherwise dominate the reference graph.
_STOP_IDENTS = frozenset(
    """
    self cls None True False get set run main init new str int float bool bytes
    list dict tuple len type object args kwargs name value data path key keys
    items result error err this super null undefined void any string number
    boolean const let var function return import export from default async await
    class def pass lambda yield with for while elif else try except finally raise
    not and the pub impl struct enum trait mod use crate mut ref func package
    interface map chan nil ctx test tests setup json then push join split append
    extend update close open read write send call apply bind next format copy
    clear pop add remove find match exec emit start stop log info warn debug
    """.split()
)
# Test files exercise the code; they are listed after it unless focused.
_TEST_FILE_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec)/|(?:^|/)test_[^/]*\.py$|_test\.(?:py|go)$"
    r"|\.(?:test|spec)\.[cm]?[jt]sx?$"
)
_TEST_FILE_WEIGHT = 0.1


@dataclass(frozen=True)
class _Def:
    """One definition line of a file, in source order."""

    name: str
    """Identifier other files reference; empty for headers that define no
    name of their own (Rust ``impl``/``mod`` blocks)."""
    depth: int
    """0 = top level, 1 = member of a class/impl/trait/mod."""
    signature: str
    parent: int = -1
    """Index of the enclosing definition in the same file, or -1."""


@dataclass(frozen=True)
class _FileInfo:
    rel: str
    lang: str
    defs: tuple[_Def, ...]
    refs: dict[str, int]


REPO_MAP_SPEC = ToolSpec(
    name="repo_map",
    kind="native",
    permission=Permission.READ_ONLY,
    description=(
        "Ranked map of the repository: source files (Python, TS/JS, Rust, Go) with "
        "their classes, functions and method signatures, most-referenced code first, "
        "trimmed to a token budget. Call it first to get oriented in a codebase instead "
        "of many ls/grep calls, then read_file what it points to. Params: path "
        "(optional subdirectory, default current dir), max_tokens (optional, default "
        f"{DEFAULT_MAX_TOKENS}, {MIN_MAX_TOKENS}-{MAX_MAX_TOKENS}), focus (optional: "
        "comma-separated file paths or identifiers to rank higher).\n\n"
        "Example: repo_map {}\n"
        'Example: repo_map {"path": "src", "max_tokens": 2048, '
        '"focus": "orchestrator.py, AgentCore"}'
    ),
    params=(
        ParamSpec(
            name="path",
            description="Subdirectory to map (default: current directory).",
            required=False,
        ),
        ParamSpec(
            name="max_tokens",
            type="integer",
            description=f"Token budget for the map (default {DEFAULT_MAX_TOKENS}).",
            required=False,
        ),
        ParamSpec(
            name="focus",
            description="Comma-separated file paths or identifiers to rank higher.",
            required=False,
        ),
    ),
)


# ── Cache ────────────────────────────────────────────────────────────

_CACHE: "OrderedDict[tuple[str, str], tuple[int, int, _FileInfo]]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


def clear_cache() -> None:
    """Drop every cached file parse (tests; workspace switches don't need it)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def _load_file(root_key: str, rel: str, path: Path, st: os.stat_result) -> _FileInfo | None:
    """Return the parsed file, reusing the cache while mtime and size match."""
    key = (root_key, rel)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit is not None and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
            _CACHE.move_to_end(key)
            return hit[2]
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    lang = _LANG_BY_SUFFIX[path.suffix.lower()]
    if b"\x00" in raw[:8192]:
        info = _FileInfo(rel=rel, lang=lang, defs=(), refs={})
    else:
        defs, refs = _parse_file(raw.decode("utf-8", errors="replace"), lang)
        info = _FileInfo(rel=rel, lang=lang, defs=tuple(defs), refs=refs)
    with _CACHE_LOCK:
        _CACHE[key] = (st.st_mtime_ns, st.st_size, info)
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_MAX_ENTRIES:
            _CACHE.popitem(last=False)
    return info


def _parse_file(text: str, lang: str) -> tuple[list[_Def], dict[str, int]]:
    """Extract ``(definitions, identifier reference counts)`` from one file."""
    if lang == "python":
        return _parse_python(text)
    return _parse_braced(text, lang)


def _count_idents(tokens: Iterable[str]) -> dict[str, int]:
    counts = Counter(t for t in tokens if len(t) >= 3 and t not in _STOP_IDENTS)
    return dict(counts)


# ── Python ───────────────────────────────────────────────────────────


def _short(node: ast.AST | None, limit: int = 60) -> str:
    if node is None:
        return ""
    try:
        text = " ".join(ast.unparse(node).split())
    except Exception:
        return "..."
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _py_arg(arg: ast.arg) -> str:
    if arg.annotation is None:
        return arg.arg
    return f"{arg.arg}: {_short(arg.annotation)}"


def _py_default(arg: ast.arg, default: ast.expr) -> str:
    value = _short(default, _DEFAULT_MAX_CHARS)
    return f" = {value}" if arg.annotation is not None else f"={value}"


def _py_params(args: ast.arguments) -> str:
    parts: list[str] = []
    positional = [*args.posonlyargs, *args.args]
    first_default = len(positional) - len(args.defaults)
    for i, arg in enumerate(positional):
        text = _py_arg(arg)
        if i >= first_default:
            text += _py_default(arg, args.defaults[i - first_default])
        parts.append(text)
        if args.posonlyargs and i == len(args.posonlyargs) - 1:
            parts.append("/")
    if args.vararg is not None:
        parts.append("*" + _py_arg(args.vararg))
    elif args.kwonlyargs:
        parts.append("*")
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        text = _py_arg(arg)
        if default is not None:
            text += _py_default(arg, default)
        parts.append(text)
    if args.kwarg is not None:
        parts.append("**" + _py_arg(args.kwarg))
    return ", ".join(parts)


def _py_signature(node: ast.AST) -> str:
    if isinstance(node, ast.ClassDef):
        bases = [_short(b) for b in node.bases]
        bases += [f"{k.arg}={_short(k.value)}" if k.arg else f"**{_short(k.value)}" for k in node.keywords]
        sig = f"class {node.name}({', '.join(bases)}):" if bases else f"class {node.name}:"
    else:
        assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        sig = f"{prefix} {node.name}({_py_params(node.args)})"
        if node.returns is not None:
            sig += f" -> {_short(node.returns)}"
    return _truncate(sig)


def _parse_python(text: str) -> tuple[list[_Def], dict[str, int]]:
    try:
        with warnings.catch_warnings():
            # Invalid escapes etc. in scanned files must not spam stderr.
            warnings.simplefilter("ignore")
            tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return [], _count_idents(_IDENT_RE.findall(text))
    defs: list[_Def] = []

    def visit(body: list[ast.stmt], depth: int, parent: int) -> None:
        for node in body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                index = len(defs)
                defs.append(_Def(node.name, depth, _py_signature(node), parent))
                # Methods (and nested classes) of top-level classes only;
                # functions nested in functions are implementation detail.
                if isinstance(node, ast.ClassDef) and depth == 0:
                    visit(node.body, 1, index)
            elif depth == 0 and isinstance(node, (ast.If, ast.Try, ast.With)):
                # ``if TYPE_CHECKING:`` blocks, try/except import fallbacks.
                visit(node.body, depth, parent)
                visit(getattr(node, "orelse", []), depth, parent)
                for handler in getattr(node, "handlers", []):
                    visit(handler.body, depth, parent)
                visit(getattr(node, "finalbody", []), depth, parent)

    visit(tree.body, 0, -1)

    def tokens() -> Iterable[str]:
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                yield node.id
            elif isinstance(node, ast.Attribute):
                yield node.attr
            elif isinstance(node, ast.alias):
                yield node.name.rpartition(".")[2]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                # String annotations ("AgentCore") and getattr(x, "name").
                if len(node.value) <= 64 and _IDENT_RE.fullmatch(node.value):
                    yield node.value

    return defs, _count_idents(tokens())


# ── TS/JS, Rust, Go (regex + brace tracking) ─────────────────────────

_STRING_RES: dict[str, re.Pattern[str]] = {
    "ts": re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`'),
    # Single-char literals only, so lifetimes ('a) are left alone.
    "rust": re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])\''),
    "go": re.compile(r'"(?:\\.|[^"\\])*"|`[^`]*`|\'(?:\\.|[^\'\\])\''),
}

_TS_NAME = r"([A-Za-z_$][\w$]*)"
_TS_TOP: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "function",
        re.compile(
            r"^(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:async\s+)?function\b\s*\*?\s*" + _TS_NAME
        ),
    ),
    (
        "class",
        re.compile(r"^(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?class\s+" + _TS_NAME),
    ),
    ("decl", re.compile(r"^(?:export\s+)?(?:default\s+)?(?:declare\s+)?interface\s+" + _TS_NAME)),
    ("decl", re.compile(r"^(?:export\s+)?(?:declare\s+)?type\s+" + _TS_NAME + r"\s*(?:<[^=]*>)?\s*=")),
    ("decl", re.compile(r"^(?:export\s+)?(?:declare\s+)?(?:const\s+)?enum\s+" + _TS_NAME)),
    (
        "arrow",
        re.compile(
            r"^(?:export\s+)?(?:const|let|var)\s+" + _TS_NAME
            + r"\s*(?::[^=]+)?=\s*(?:async\s+)?(?:function\b|\(|<|[A-Za-z_$][\w$]*\s*=>)"
        ),
    ),
)
_TS_MEMBER: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "function",
        re.compile(
            r"^(?:(?:public|protected|static|async|override|abstract|readonly|declare|get|set)\s+)*"
            r"\*?\s*" + _TS_NAME + r"\s*(?:<[^>]*>)?\s*\("
        ),
    ),
    (
        "arrow",
        re.compile(
            r"^(?:(?:public|protected|static|readonly)\s+)*" + _TS_NAME
            + r"\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\(|<|[A-Za-z_$][\w$]*\s*=>)"
        ),
    ),
)
_TS_NOT_MEMBERS = frozenset(
    {"if", "for", "while", "switch", "catch", "return", "function", "with", "super", "this"}
)

_RS_VIS = r"(?:pub(?:\s*\([^)]*\))?\s+)?"
_RS_TOP: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "function",
        re.compile(
            "^" + _RS_VIS + r"(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?"
            r'(?:extern\s+(?:"[^"]*"\s+)?)?fn\s+([A-Za-z_]\w*)'
        ),
    ),
    ("decl", re.compile("^" + _RS_VIS + r"(?:struct|enum|union)\s+([A-Za-z_]\w*)")),
    ("container", re.compile("^" + _RS_VIS + r"(?:unsafe\s+)?(?:auto\s+)?trait\s+([A-Za-z_]\w*)")),
    # impl/mod headers group members but define no name of their own.
    ("block", re.compile(r"^(?:unsafe\s+)?impl\b()")),
    ("block", re.compile("^" + _RS_VIS + r"mod\s+[A-Za-z_]\w*()")),
)

_GO_TOP: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("function", re.compile(r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)")),
    ("decl", re.compile(r"^type\s+([A-Za-z_]\w*)")),
)

_PATTERNS: dict[str, tuple[tuple[tuple[str, re.Pattern[str]], ...], tuple[tuple[str, re.Pattern[str]], ...]]] = {
    "ts": (_TS_TOP, _TS_MEMBER),
    "rust": (_RS_TOP, _RS_TOP),
    "go": (_GO_TOP, ()),
}
# Kinds whose ``{...}`` body holds members worth listing.
_CONTAINER_KINDS = {"ts": {"class"}, "rust": {"container", "block"}, "go": set()}


def _blank_string(match: re.Match[str]) -> str:
    text = match.group(0)
    return text[0] + " " * (len(text) - 2) + text[-1]


def _clean_lines(text: str, string_re: re.Pattern[str]) -> tuple[list[str], list[str]]:
    """Return ``(code, display)`` lines with comments removed.

    ``code`` also has string contents blanked (same length, so brace counting
    ignores ``"{"``); ``display`` keeps the strings for signatures. Both
    stay column-aligned, which :func:`_signature` relies on.
    """
    code_out: list[str] = []
    display_out: list[str] = []
    in_block = False
    for raw in text.splitlines():
        blanked = string_re.sub(_blank_string, raw)
        keep: list[tuple[int, int]] = []
        i = 0
        while i < len(blanked):
            if in_block:
                end = blanked.find("*/", i)
                if end < 0:
                    break
                i = end + 2
                in_block = False
                continue
            line_comment = blanked.find("//", i)
            block_comment = blanked.find("/*", i)
            if line_comment >= 0 and (block_comment < 0 or line_comment < block_comment):
                keep.append((i, line_comment))
                break
            if block_comment >= 0:
                keep.append((i, block_comment))
                in_block = True
                i = block_comment + 2
                continue
            keep.append((i, len(blanked)))
            break
        code_out.append("".join(blanked[a:b] for a, b in keep))
        display_out.append("".join(raw[a:b] for a, b in keep))
    return code_out, display_out


def _signature(code: list[str], display: list[str], start: int, kind: str) -> str | None:
    """One-line declaration starting at ``start``, without its body.

    Lines are joined until parentheses balance (multi-line parameter lists),
    then cut at the body: ``=>`` for arrow functions, else ``{`` or ``;``.
    Returns ``None`` for an ``arrow`` candidate that is not a function.
    """
    code_parts: list[str] = []
    display_parts: list[str] = []
    balance = 0
    for j in range(start, min(len(code), start + 8)):
        line = code[j]
        lead = len(line) - len(line.lstrip())
        end = len(line.rstrip())
        code_parts.append(line[lead:end])
        display_parts.append(display[j][lead:end])
        balance += line.count("(") - line.count(")")
        if balance <= 0:
            break
    joined_code = " ".join(code_parts)
    joined_display = " ".join(display_parts)
    depth = 0
    cut = len(joined_code)
    found_arrow = False
    for i, ch in enumerate(joined_code):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif depth <= 0:
            if kind == "arrow" and joined_code.startswith("=>", i):
                cut, found_arrow = i, True
                break
            if ch == "{" or (ch == ";" and kind != "arrow"):
                cut = i
                break
    if kind == "arrow" and not found_arrow and not re.search(r"\bfunction\b", joined_code[:cut]):
        return None
    sig = " ".join(joined_display[:cut].split()).rstrip("=: ").rstrip()
    return _truncate(sig) if sig else None


def _parse_braced(text: str, lang: str) -> tuple[list[_Def], dict[str, int]]:
    code, display = _clean_lines(text, _STRING_RES[lang])
    top_patterns, member_patterns = _PATTERNS[lang]
    container_kinds = _CONTAINER_KINDS[lang]
    defs: list[_Def] = []
    depth = 0
    # Open containers as (brace depth of their body, def index).
    containers: list[tuple[int, int]] = []
    pending: tuple[int, int, int] | None = None  # (body depth, def index, lines left)
    raw_lines = text.splitlines()  # same split as _clean_lines
    for i, line in enumerate(code):
        stripped = line.strip()
        if stripped and raw_lines[i][:1] not in (" ", "\t") and depth > 0:
            # Top-level code starts at column 0; resync if a string or regex
            # literal threw the brace count off. A column-0 ``}`` closes a
            # top-level block, so the depth before it is 1.
            if stripped.startswith("}"):
                depth = 1
            elif _match(top_patterns, stripped):
                depth = 0
                containers.clear()
                pending = None
        while containers and depth < containers[-1][0]:
            containers.pop()
        found: tuple[str, str] | None = None
        member = False
        if stripped and depth == 0:
            found = _match(top_patterns, stripped)
        elif stripped and containers and depth == containers[-1][0] and member_patterns:
            found = _match(member_patterns, stripped)
            member = found is not None
            if member and lang == "ts" and (
                found[1] in _TS_NOT_MEMBERS or stripped.startswith(("private ", "#"))
            ):
                found = None
        if found is not None:
            kind, name = found
            sig = _signature(code, display, i, kind)
            if sig is not None:
                index = len(defs)
                parent = containers[-1][1] if member else -1
                defs.append(_Def(name, 1 if member else 0, sig, parent))
                if not member and kind in container_kinds:
                    pending = (depth + 1, index, 6)
        depth = max(0, depth + line.count("{") - line.count("}"))
        if pending is not None:
            body_depth, index, left = pending
            if depth >= body_depth:
                containers.append((body_depth, index))
                pending = None
            elif "{" in line or ";" in line or left <= 1:
                pending = None  # one-line body (`class A {}`) or `mod foo;`
            else:
                pending = (body_depth, index, left - 1)
    return defs, _count_idents(_IDENT_RE.findall("\n".join(code)))


def _match(
    patterns: tuple[tuple[str, re.Pattern[str]], ...], line: str
) -> tuple[str, str] | None:
    for kind, pattern in patterns:
        m = pattern.match(line)
        if m:
            return kind, m.group(1)
    return None


def _truncate(sig: str) -> str:
    return sig if len(sig) <= _SIG_MAX_CHARS else sig[: _SIG_MAX_CHARS - 3] + "..."


# ── Walking ──────────────────────────────────────────────────────────


def _walk(root: Path, base: Path) -> tuple[list[tuple[str, Path, os.stat_result]], bool]:
    """Source files under ``base`` as ``(rel-to-root, path, stat)``; ``capped``.

    Ignore files (``.gitignore`` & co.) apply from the directory holding them
    down, so a nested ``extensions/x/.gitignore`` hiding ``out/`` is honoured.
    """
    from codeagents.rag.workspace_index import DEFAULT_EXCLUDES, IgnoreRules

    def with_local(rules: list[IgnoreRules], directory: Path) -> list[IgnoreRules]:
        local = IgnoreRules.from_workspace(directory)
        return [*rules, local] if local.patterns else rules

    def ignored(rules: list[IgnoreRules], path: Path) -> bool:
        return any(r.ignores(path) for r in rules)

    rules: list[IgnoreRules] = []
    for parent in reversed(base.parents):
        if parent.is_relative_to(root):
            rules = with_local(rules, parent)
    rules_by_dir = {str(base): rules}
    found: list[tuple[str, Path, os.stat_result]] = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        rules = rules_by_dir.pop(dirpath)
        # Case-insensitive volumes can match .GitIgnore when opening .gitignore.
        if any(n.startswith(".") and n.casefold() in IgnoreRules.FILENAMES for n in filenames):
            rules = with_local(rules, current)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in DEFAULT_EXCLUDES
            and not d.startswith(".")
            and not ignored(rules, current / d)
        )
        for d in dirnames:
            rules_by_dir[os.path.join(dirpath, d)] = rules
        for fname in sorted(filenames):
            if fname.startswith(".") or fname.endswith(".min.js"):
                continue
            if os.path.splitext(fname)[1].lower() not in _LANG_BY_SUFFIX:
                continue
            path = current / fname
            try:
                st = path.lstat()
            except OSError:
                continue
            # Symlinks are skipped: they may point outside the workspace.
            if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_FILE_BYTES:
                continue
            if ignored(rules, path):
                continue
            found.append((path.relative_to(root).as_posix(), path, st))
            if len(found) >= MAX_FILES:
                return found, True
    return found, False


# ── Ranking ──────────────────────────────────────────────────────────


def _name_weight(name: str, focus_idents: set[str]) -> float:
    """How much a reference to ``name`` says about the file defining it."""
    weight = 1.0
    if name in focus_idents:
        weight *= _FOCUS_WEIGHT
    # Long snake_case/CamelCase names (``load_app_config``, ``AgentCore``)
    # are precise; short plain words (``text``, ``status``) mostly collide
    # with locals and attributes of unrelated objects.
    core = name.strip("_")
    if len(core) >= 8 and ("_" in core or (not core.isupper() and not core.islower())):
        weight *= _DISTINCTIVE_WEIGHT
    if name.startswith("_"):
        weight *= _PRIVATE_WEIGHT
    return weight


def _rankable(name: str) -> bool:
    return len(name) >= 3 and name not in _STOP_IDENTS


def _pagerank(
    nodes: list[str], edges: dict[str, dict[str, float]], personalization: dict[str, float]
) -> dict[str, float]:
    """Weighted PageRank by power iteration; dangling mass follows ``personalization``."""
    total_p = sum(personalization.values()) or 1.0
    p = {node: personalization.get(node, 0.0) / total_p for node in nodes}
    out_total = {src: sum(dsts.values()) for src, dsts in edges.items()}
    rank = dict(p)
    for _ in range(_PAGERANK_ITERATIONS):
        new = {node: (1.0 - _DAMPING) * p[node] for node in nodes}
        dangling = 0.0
        for node in nodes:
            total = out_total.get(node, 0.0)
            if total <= 0:
                dangling += rank[node]
                continue
            share = _DAMPING * rank[node] / total
            for dst, weight in edges[node].items():
                new[dst] += share * weight
        if dangling:
            for node in nodes:
                new[node] += _DAMPING * dangling * p[node]
        rank = new
    return rank


def _resolve_focus(
    tokens: list[str], rels: list[str], root: Path
) -> tuple[set[str], set[str]]:
    """Split ``focus`` tokens into ``(focus files, focus identifiers)``."""
    files: set[str] = set()
    idents: set[str] = set()
    for token in tokens:
        norm = token.replace("\\", "/")
        if os.path.isabs(norm):
            try:
                norm = Path(norm).resolve().relative_to(root).as_posix()
            except ValueError:
                continue
        norm = norm.removeprefix("./").strip("/")
        if not norm:
            continue
        if "/" in norm or os.path.splitext(norm)[1].lower() in _LANG_BY_SUFFIX:
            for rel in rels:
                if rel == norm or rel.endswith("/" + norm) or rel.startswith(norm + "/"):
                    files.add(rel)
        else:
            idents.add(norm)
            # A module name (``orchestrator``) also focuses its file.
            files.update(rel for rel in rels if Path(rel).stem == norm)
    return files, idents


def _rank_definitions(
    infos: list[_FileInfo], focus_files: set[str], focus_idents: set[str]
) -> list[tuple[float, str, int]]:
    """Return ``(score, rel, def index)`` for every definition, best first."""
    # Keyed by language too: a Python file naming ``ModelProfile`` never
    # means the Rust struct of the same name.
    definers: dict[tuple[str, str], set[str]] = defaultdict(set)
    for info in infos:
        for d in info.defs:
            if d.name and _rankable(d.name):
                definers[(info.lang, d.name)].add(info.rel)

    edges: dict[str, dict[str, float]] = {}
    # (defining file, name) -> weighted reference count from other files.
    external: dict[tuple[str, str], float] = defaultdict(float)
    for info in infos:
        out: dict[str, float] = {}
        for name, count in info.refs.items():
            owners = definers.get((info.lang, name))
            # A local definition shadows same-named ones elsewhere.
            if not owners or info.rel in owners or len(owners) > _MAX_DEFINERS:
                continue
            weight = _name_weight(name, focus_idents) / len(owners)
            for owner in owners:
                out[owner] = out.get(owner, 0.0) + math.sqrt(count) * weight
                external[(owner, name)] += count * weight
        if out:
            edges[info.rel] = out

    nodes = [info.rel for info in infos]
    focus_nodes = set(focus_files)
    for (_lang, name), owners in definers.items():
        if name in focus_idents:
            focus_nodes.update(owners)
    if focus_nodes:
        uniform = (1.0 - _FOCUS_MASS) / len(nodes)
        boost = _FOCUS_MASS / len(focus_nodes)
        personalization = {n: uniform + (boost if n in focus_nodes else 0.0) for n in nodes}
    else:
        personalization = {n: 1.0 for n in nodes}
    file_rank = _pagerank(nodes, edges, personalization)

    ranked: list[tuple[float, str, int]] = []
    for info in infos:
        if not info.defs:
            continue
        weights = []
        for d in info.defs:
            refs = external.get((info.rel, d.name), 0.0) if d.name else 0.0
            weights.append(refs + _UNREFERENCED_WEIGHT * _name_weight(d.name, focus_idents))
        total = sum(weights)
        rank = file_rank[info.rel]
        if info.rel not in focus_nodes and _TEST_FILE_RE.search(info.rel):
            rank *= _TEST_FILE_WEIGHT
        scores = [rank * w / total for w in weights]
        for index, d in enumerate(info.defs):
            # A constructor's signature is the class's API: list it right after.
            if d.parent >= 0 and d.name in ("__init__", "constructor"):
                scores[index] = scores[d.parent] * 0.9
        ranked.extend((score, info.rel, index) for index, score in enumerate(scores))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    return ranked


# ── Rendering ────────────────────────────────────────────────────────


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars per token) used for the budget."""
    return math.ceil(len(text) / 4)


def _render(ranked: list[tuple[float, str, int]], by_rel: dict[str, _FileInfo]) -> tuple[str, int]:
    """Render the chosen definitions grouped by file; returns ``(text, files)``."""
    order: list[str] = []
    chosen: dict[str, set[int]] = {}
    for _score, rel, index in ranked:
        if rel not in chosen:
            chosen[rel] = set()
            order.append(rel)
        chosen[rel].add(index)
    lines: list[str] = []
    for rel in order:
        defs = by_rel[rel].defs
        keep = set(chosen[rel])
        for index in chosen[rel]:
            parent = defs[index].parent
            while parent >= 0 and parent not in keep:
                keep.add(parent)
                parent = defs[parent].parent
        lines.append(f"{rel}:")
        lines.extend("│" + "    " * defs[i].depth + defs[i].signature for i in sorted(keep))
    return "\n".join(lines), len(order)


def build_repo_map(
    root: Path,
    base: Path,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    focus: Iterable[str] = (),
) -> dict[str, Any]:
    """Map the source files under ``base`` (inside workspace ``root``)."""
    root = Path(root).resolve()
    base = Path(base).resolve()
    files, capped = _walk(root, base)
    root_key = str(root)
    infos = [
        info
        for rel, path, st in files
        if (info := _load_file(root_key, rel, path, st)) is not None
    ]
    by_rel = {info.rel: info for info in infos}
    shown_path = base.relative_to(root).as_posix() if base != root else "."
    total = len(infos)
    if not any(info.defs for info in infos):
        return {
            "map": "",
            "path": shown_path,
            "files": 0,
            "total_files": total,
            "note": f"No Python/TS/JS/Rust/Go definitions found under {shown_path}.",
        }

    focus_files, focus_idents = _resolve_focus(list(focus), list(by_rel), root)
    ranked = _rank_definitions(infos, focus_files, focus_idents)
    with_defs = sum(1 for info in infos if info.defs)

    def compose(count: int) -> tuple[str, int]:
        body, shown = _render(ranked[:count], by_rel)
        header = f"Repo map ({shown_path}): {shown} of {total} files, most-referenced first."
        parts = [header, body] if body else [header]
        if count < len(ranked):
            hidden = with_defs - shown
            more = f"{hidden} more files and " if hidden else ""
            parts.append(
                f"... {more}{len(ranked) - count} more definitions not shown; "
                "raise max_tokens, pass focus, or narrow path."
            )
        return "\n".join(parts), shown

    # Largest prefix of the ranking that fits; rendering grows with count.
    low, high = 0, len(ranked)
    fitted, best = 0, compose(0)
    while low <= high:
        mid = (low + high) // 2
        candidate = compose(mid)
        if estimate_tokens(candidate[0]) <= max_tokens:
            fitted, best, low = mid, candidate, mid + 1
        else:
            high = mid - 1
    text, shown = best
    result: dict[str, Any] = {
        "map": text,
        "path": shown_path,
        "files": shown,
        "total_files": total,
        "tokens": estimate_tokens(text),
        "truncated": fitted < len(ranked),
    }
    if capped:
        result["scan_capped"] = f"stopped after {MAX_FILES} files; pass a narrower path"
    return result


# ── Tool entry point ─────────────────────────────────────────────────


def _parse_focus(raw: Any) -> list[str]:
    if isinstance(raw, (list, tuple)):
        items = [str(x) for x in raw]
    elif isinstance(raw, str):
        items = re.split(r"[,\s]+", raw)
    else:
        items = []
    return [item.strip() for item in items if item.strip()]


def _parse_max_tokens(raw: Any) -> int:
    try:
        value = int(raw) if raw is not None and raw != "" else DEFAULT_MAX_TOKENS
    except (TypeError, ValueError):
        value = DEFAULT_MAX_TOKENS
    return max(MIN_MAX_TOKENS, min(value, MAX_MAX_TOKENS))


def repo_map(workspace: Workspace, args: dict[str, Any]) -> dict[str, Any]:
    raw_path = args.get("path")
    if raw_path is None or not str(raw_path).strip():
        # The current directory, unless the agent cd-ed out of the workspace.
        base = workspace.cwd if workspace.is_inside_root(workspace.cwd) else workspace.root
        raw_path = "."
    else:
        base = workspace.resolve_for_read(str(raw_path).strip())
        if not workspace.is_inside_root(base):
            return {"error": f"Path is outside the workspace: {raw_path}"}
    if not base.exists():
        return {"error": f"Path not found: {raw_path}"}
    if not base.is_dir():
        return {
            "error": f"Not a directory: {raw_path}. Map its folder and pass the file as focus."
        }
    return build_repo_map(
        workspace.root,
        base,
        max_tokens=_parse_max_tokens(args.get("max_tokens")),
        focus=_parse_focus(args.get("focus")),
    )


def register_repo_map_tools(registry: ToolRegistry, workspace: Workspace) -> None:
    registry.register(REPO_MAP_SPEC, handler=lambda args: repo_map(workspace, args))


__all__ = [
    "REPO_MAP_SPEC",
    "build_repo_map",
    "clear_cache",
    "estimate_tokens",
    "register_repo_map_tools",
    "repo_map",
]
