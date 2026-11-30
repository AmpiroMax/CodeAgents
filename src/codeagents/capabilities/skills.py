"""Agent Skills (agentskills.io ``SKILL.md`` format) with progressive disclosure.

Only ``name — description`` of each skill goes into the system prompt; the
body is loaded on demand by the ``use_skill`` tool. That keeps the always-on
cost at a few hundred tokens however many skills are installed, which is
what matters for 32k-context local models.

A skill is a folder with a ``SKILL.md``::

    ---
    name: browser-game
    description: Build a small canvas game and self-check it with node.
    ---
    # Markdown instructions …

plus any supporting files (scripts, references) the instructions point to.

Discovery order — the first skill with a given name wins, so a project can
override a user or built-in skill:

1. ``<workspace>/.codeagents/skills/*/SKILL.md``
2. ``<workspace>/.claude/skills/*/SKILL.md`` (Claude Code compatibility)
3. ``~/.codeagents/skills/*/SKILL.md`` (``CODEAGENTS_USER_SKILLS_DIR`` overrides)
4. ``registry/skills/*/SKILL.md`` (built-in)
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from codeagents.core.config import PROJECT_ROOT

SKILL_FILE = "SKILL.md"
BUILTIN_SKILLS_DIR = PROJECT_ROOT / "registry" / "skills"

# The listing is part of the cached prompt prefix on every request: keep it
# bounded no matter how many skills a user installs.
MAX_SKILLS_IN_PROMPT = 30
MAX_SKILLS_SECTION_CHARS = 1500
MAX_DESCRIPTION_CHARS = 160
MAX_SKILL_MATCHES = 8
# What use_skill returns per call (a SKILL.md is meant to be short; this is
# a guard against a huge one flooding a 32k window).
MAX_BODY_CHARS = 8000
MAX_LISTED_FILES = 40
# SKILL.md files bigger than this are not skills, they are accidents.
_MAX_SKILL_FILE_BYTES = 512 * 1024
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    dir: Path
    source: str  # project | claude | user | builtin
    body: str
    meta: dict[str, Any]

    @property
    def skill_file(self) -> Path:
        return self.dir / SKILL_FILE


# ── Frontmatter ─────────────────────────────────────────────────────────


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split a SKILL.md into ``(frontmatter, body)``.

    A deliberately small YAML subset (PyYAML is not a dependency): top-level
    ``key: value`` scalars, quoted strings, ``|``/``>`` block scalars, plain
    scalars continued on indented lines, and one level of nested
    ``key: value`` maps or ``- item`` lists (e.g. ``metadata:``). Anything
    fancier is ignored rather than failing — only ``name`` and
    ``description`` are load-bearing.
    """
    text = text.lstrip("﻿")
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return {}, text
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() in ("---", "..."):
            end = i
            break
    if end is None:
        return {}, text
    meta = _parse_block([line.rstrip("\r\n") for line in lines[1:end]])
    body = "".join(lines[end + 1 :]).lstrip("\r\n")
    return meta, body


_KEY_RE = re.compile(r"^([A-Za-z0-9_][A-Za-z0-9_.-]*)\s*:(?:\s+(.*))?$")


def _parse_block(lines: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#") or line[:1] in (" ", "\t"):
            i += 1
            continue
        m = _KEY_RE.match(line.rstrip())
        if not m:
            i += 1
            continue
        key, raw = m.group(1), (m.group(2) or "").strip()
        # Indented lines that follow belong to this key.
        j = i + 1
        child: list[str] = []
        while j < len(lines) and (not lines[j].strip() or lines[j][:1] in (" ", "\t")):
            child.append(lines[j])
            j += 1
        while child and not child[-1].strip():
            child.pop()
        if raw[:1] in ("|", ">"):
            out[key] = _block_scalar(raw, child)
        elif raw:
            value = _scalar(raw)
            if child and isinstance(value, str) and raw[:1] not in ('"', "'"):
                # Plain scalar folded over several lines.
                value = " ".join([value, *(c.strip() for c in child if c.strip())])
            out[key] = value
        else:
            out[key] = _nested(child)
        i = j
    return out


def _block_scalar(indicator: str, child: list[str]) -> str:
    texts = _dedent(child)
    if indicator.startswith("|"):
        value = "\n".join(texts)
    else:
        # Folded: lines join with spaces, blank lines become paragraph breaks.
        paragraphs: list[str] = []
        current: list[str] = []
        for t in texts:
            if t.strip():
                current.append(t.strip())
            elif current:
                paragraphs.append(" ".join(current))
                current = []
        if current:
            paragraphs.append(" ".join(current))
        value = "\n".join(paragraphs)
    return value if indicator.endswith("+") else value.rstrip("\n")


def _dedent(lines: list[str]) -> list[str]:
    indents = [len(t) - len(t.lstrip()) for t in lines if t.strip()]
    cut = min(indents) if indents else 0
    return [t[cut:] if t.strip() else "" for t in lines]


def _nested(child: list[str]) -> Any:
    texts = [t.strip() for t in child if t.strip() and not t.strip().startswith("#")]
    if not texts:
        return ""
    if all(t.startswith("- ") or t == "-" for t in texts):
        return [_scalar(t[1:].strip()) for t in texts]
    nested: dict[str, Any] = {}
    for t in texts:
        m = _KEY_RE.match(t)
        if m:
            nested[m.group(1)] = _scalar((m.group(2) or "").strip())
    return nested


def _scalar(raw: str) -> Any:
    if raw.startswith('"'):
        end = raw.rfind('"')
        inner = raw[: end + 1] if end > 0 else raw + '"'
        try:
            return json.loads(inner)
        except ValueError:
            return inner.strip('"')
    if raw.startswith("'"):
        end = raw.rfind("'")
        inner = raw[1:end] if end > 0 else raw[1:]
        return inner.replace("''", "'")
    # YAML: `` #`` starts a comment in a plain scalar.
    hash_at = raw.find(" #")
    if hash_at != -1:
        raw = raw[:hash_at].rstrip()
    if raw.startswith("[") and raw.endswith("]"):
        return [_scalar(p.strip()) for p in raw[1:-1].split(",") if p.strip()]
    lowered = raw.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    return raw


# ── Discovery ───────────────────────────────────────────────────────────


def user_skills_dir() -> Path:
    raw = os.environ.get("CODEAGENTS_USER_SKILLS_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".codeagents" / "skills"


def skill_roots(workspace_root: Path | str | None) -> list[tuple[str, Path]]:
    """``(source, dir)`` pairs in precedence order."""
    roots: list[tuple[str, Path]] = []
    if workspace_root is not None:
        root = Path(workspace_root)
        roots.append(("project", root / ".codeagents" / "skills"))
        roots.append(("claude", root / ".claude" / "skills"))
    roots.append(("user", user_skills_dir()))
    roots.append(("builtin", BUILTIN_SKILLS_DIR))
    return roots


def load_skill(skill_dir: Path, *, source: str) -> Skill | None:
    """Parse ``skill_dir/SKILL.md``; ``None`` if it is missing or unusable."""
    path = skill_dir / SKILL_FILE
    try:
        if not path.is_file() or path.stat().st_size > _MAX_SKILL_FILE_BYTES:
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    meta, body = parse_frontmatter(text)
    name = meta.get("name")
    if not isinstance(name, str) or not _NAME_RE.match(name.strip()):
        name = skill_dir.name
    name = name.strip()
    if not _NAME_RE.match(name):
        return None
    description = meta.get("description")
    if not isinstance(description, str) or not description.strip():
        # Same fallback as Claude Code: the first paragraph of the body.
        description = _first_paragraph(body)
    description = " ".join(description.split())
    if not description:
        return None
    return Skill(
        name=name,
        description=description,
        dir=skill_dir.resolve(),
        source=source,
        body=body,
        meta=meta,
    )


def _first_paragraph(body: str) -> str:
    para: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            if para:
                break
            continue
        if stripped.startswith("#") or stripped.startswith("```"):
            if para:
                break
            continue
        para.append(stripped)
    return " ".join(para)


def discover_skills(workspace_root: Path | str | None) -> list[Skill]:
    """All skills visible from ``workspace_root``, sorted by name.

    Sorting (instead of discovery order) keeps the prompt listing — part of
    the cached prefix — identical across runs and machines.
    """
    found: dict[str, Skill] = {}
    for source, base in skill_roots(workspace_root):
        try:
            candidates = sorted(p for p in base.iterdir() if p.is_dir())
        except OSError:
            continue
        for skill_dir in candidates:
            if skill_dir.name.startswith("."):
                continue
            skill = load_skill(skill_dir, source=source)
            if skill is None:
                continue
            found.setdefault(skill.name.lower(), skill)
    return sorted(found.values(), key=lambda s: s.name.lower())


def find_skill(skills: list[Skill], name: str) -> Skill | None:
    wanted = (name or "").strip()
    if not wanted:
        return None
    for skill in skills:
        if skill.name == wanted:
            return skill
    lowered = wanted.lower()
    for skill in skills:
        if skill.name.lower() == lowered or skill.dir.name.lower() == lowered:
            return skill
    return None


# ── Prompt section ──────────────────────────────────────────────────────


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    space = cut.rfind(" ")
    if space > limit * 0.6:
        cut = cut[:space]
    return cut.rstrip(" ,.;:") + "…"


def skills_prompt_section(skills: list[Skill]) -> str:
    """Compact ``## Skills`` listing for the system prompt ("" if none)."""
    if not skills:
        return ""
    header = [
        "## Skills",
        "Short how-to guides for specific kinds of tasks. When the task matches one, "
        "call use_skill with its name before you start, then follow it.",
    ]
    entries: list[str] = []
    used = 0
    for skill in skills[:MAX_SKILLS_IN_PROMPT]:
        line = f"- {skill.name} — {_clip(skill.description, MAX_DESCRIPTION_CHARS)}"
        if used + len(line) + 1 > MAX_SKILLS_SECTION_CHARS:
            break
        entries.append(line)
        used += len(line) + 1
    hidden = len(skills) - len(entries)
    if hidden:
        entries.append(f"Search {hidden} more skills with use_skill and a query.")
    return "\n".join([*header, *entries])


# ── use_skill ───────────────────────────────────────────────────────────


def _skill_files(skill: Skill) -> list[str]:
    files: list[str] = []
    try:
        for path in sorted(skill.dir.rglob("*")):
            if len(files) >= MAX_LISTED_FILES:
                files.append("…")
                break
            rel = path.relative_to(skill.dir)
            if path.is_dir() or rel.as_posix() == SKILL_FILE:
                continue
            if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                continue
            files.append(rel.as_posix())
    except OSError:
        pass
    return files


def _cap(text: str, limit: int, hint: str) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return f"{text[:limit]}\n…[truncated at {limit} of {len(text)} chars; {hint}]", True


def use_skill(workspace_root: Path | str | None, args: dict[str, Any]) -> dict[str, Any]:
    """Search skill metadata or load a skill's instructions or supporting file."""
    if "query" in args:
        query = args["query"]
        if not isinstance(query, str) or not query.strip() or set(args) != {"query"}:
            return {"error": "Pass a non-empty query by itself to search skills."}
        query = query.strip().casefold()
        matches = [
            {"name": s.name, "description": _clip(s.description, MAX_DESCRIPTION_CHARS)}
            for s in discover_skills(workspace_root)
            if query in s.name.casefold() or query in s.description.casefold()
        ]
        return {"matches": matches[:MAX_SKILL_MATCHES], "total": len(matches)}

    name = args.get("name")
    if not isinstance(name, str) or not name.strip():
        return {"error": "Pass a skill name to load it or a query to search."}
    skills = discover_skills(workspace_root)
    skill = find_skill(skills, name)
    if skill is None:
        return {
            "error": f"Unknown skill {name!r}.",
            "available": [s.name for s in skills],
        }
    file_arg = args.get("file")
    if isinstance(file_arg, str) and file_arg.strip():
        return _read_skill_file(skill, file_arg.strip())
    body, truncated = _cap(
        skill.body.strip(), MAX_BODY_CHARS, f"read_file {skill.skill_file} for the rest"
    )
    out: dict[str, Any] = {
        "name": skill.name,
        "description": skill.description,
        "source": skill.source,
        "dir": str(skill.dir),
        "instructions": body,
    }
    if truncated:
        out["truncated"] = True
    files = _skill_files(skill)
    if files:
        out["files"] = files
        out["files_hint"] = (
            "Paths in the instructions are relative to dir. Read a file with "
            'use_skill {"name": ..., "file": "<path>"} or read_file <dir>/<path>; '
            "run scripts with bash."
        )
    return out


def _read_skill_file(skill: Skill, rel: str) -> dict[str, Any]:
    try:
        target = (skill.dir / rel).resolve()
        target.relative_to(skill.dir)
    except (OSError, ValueError):
        return {"error": f"{rel!r} is not inside the skill folder {skill.dir}."}
    if not target.is_file():
        return {"error": f"No file {rel!r} in skill {skill.name}.", "files": _skill_files(skill)}
    try:
        raw = target.read_bytes()
    except OSError as exc:
        return {"error": f"Cannot read {rel!r}: {exc}"}
    if b"\x00" in raw[:4096]:
        return {"error": f"{rel!r} is a binary file; use it via bash instead.", "path": str(target)}
    content, truncated = _cap(
        raw.decode("utf-8", errors="replace"),
        MAX_BODY_CHARS,
        f"read_file {target} with offset/limit for the rest",
    )
    out: dict[str, Any] = {"name": skill.name, "file": rel, "path": str(target), "content": content}
    if truncated:
        out["truncated"] = True
    return out


__all__ = [
    "BUILTIN_SKILLS_DIR",
    "MAX_BODY_CHARS",
    "Skill",
    "discover_skills",
    "find_skill",
    "load_skill",
    "parse_frontmatter",
    "skill_roots",
    "skills_prompt_section",
    "use_skill",
    "user_skills_dir",
]
