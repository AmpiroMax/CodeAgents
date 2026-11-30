"""Recognise and render foreground shell inspections for the approval policy.

Only the rendered script is executed on this path. Unrecognised shell syntax
and program options go through the normal approval path. Literal path aliases
are substituted here, never exported to the child environment.
"""
from __future__ import annotations

import re
import shlex
from functools import lru_cache
from pathlib import Path
from typing import Any

import bashlex


# Keep option sets narrow: e.g. file -C writes a database, and rg --pre
# invokes another program. Utility names alone say nothing about effects.
_FLAGS = {
    "ls": r"-[alhdirStRF1]+", "pwd": r"-[LP]", "cat": r"-[bnsvET]+",
    "grep": r"-(?:[EinFrRlwhcvoHs]+|m[0-9]+)",
    "rg": r"(?:-[inFlwvoSH]+|--files|--line-number|--hidden)",
    "head": r"-(?:[0-9]+|[nc])", "tail": r"-(?:[0-9]+|[nc])",
    "wc": r"-[clmw]+", "file": r"-[bhL]+", "nm": r"-[gUn]+",
    "otool": r"-L", "echo": r"-n",
}
_FIND_PREDICATES = {"-name", "-iname", "-path", "-type", "-maxdepth", "-mindepth"}
_FIXED_VERSIONS = {"g++", "c++", "clang++", "clang", "cmake"}


def _find_args(args: list[str]) -> bool:
    index = 0
    while index < len(args) and not args[index].startswith("-"):
        if args[index] in {"/", "!", "(", ")"}:
            return False
        index += 1
    if not index:
        return False
    while index < len(args):
        flag = args[index]
        index += 1
        if flag in _FIND_PREDICATES and index < len(args):
            index += 1
        elif flag not in {"-o", "-a", "-not", "-print"}:
            return False
    return True


def _allowed(argv: list[str]) -> bool:
    name, *args = argv
    if any(arg.startswith("@") for arg in args):
        return False
    if name == "find":
        return _find_args(args)
    if name in _FIXED_VERSIONS:
        return args == ["--version"]
    flags = _FLAGS.get(name)
    return flags is not None and all(
        not arg.startswith("-") or arg in {"-", "--"} or name == "echo"
        or re.fullmatch(flags, arg) for arg in args
    )


class _Unrecognised(ValueError):
    pass


def _word(node: Any, source: str, aliases: dict[str, str]) -> str:
    raw = source[slice(*node.pos)]
    if node.parts:
        if len(node.parts) != 1 or node.parts[0].kind != "parameter":
            raise _Unrecognised
        var = node.parts[0].value
        # Only names set to literal paths in this same sequence.
        match = re.fullmatch(r'("?)\$([A-Z])(/[\w./+-]*)?\1', raw)
        if not match or match[2] != var or var not in aliases:
            raise _Unrecognised
        return aliases[var] + (match[3] or "")
    if raw.startswith(("'", '"')) and raw.endswith(raw[0]) and raw.count(raw[0]) == 2:
        return shlex.split(raw)[0]
    if not re.fullmatch(r"[\w./~:+,=%@-]+", raw):
        raise _Unrecognised
    return str(Path(raw).expanduser()) if raw.startswith("~/") else raw


def _render(node: Any, source: str, aliases: dict[str, str]) -> str:
    if node.kind in {"list", "pipeline"}:
        return " ".join(_render(part, source, aliases) for part in node.parts)
    if node.kind == "operator" and node.op in {";", "&&", "||", "\n"}:
        return node.op
    if node.kind == "pipe" and node.pipe == "|":
        return "|"
    if node.kind != "command":
        raise _Unrecognised
    if len(node.parts) == 1 and node.parts[0].kind == "assignment":
        match = re.fullmatch(r"([A-Z])=(/[\w./+-]+)", source[slice(*node.pos)])
        # A leading unconditional assignment has a fixed value in later stages.
        if not match or source[:node.pos[0]].strip() or not re.match(
            r"[ \t]*[;\n]", source[node.pos[1]:]
        ):
            raise _Unrecognised
        aliases[match[1]] = match[2]
        return ":"

    argv = []
    quiet = False
    for part in node.parts:
        if part.kind == "word":
            argv.append(_word(part, source, aliases))
        elif part.kind == "redirect" and source[slice(*part.pos)] == "2>/dev/null":
            quiet = True
        else:
            raise _Unrecognised
    if not argv or not _allowed(argv):
        raise _Unrecognised
    if argv[0] == "rg":
        argv.insert(1, "--no-config")
    return "command " + shlex.join(argv) + (" 2>/dev/null" if quiet else "")


@lru_cache(maxsize=128)
def inspection_script(command: str) -> str | None:
    if not command or len(command) > 8192 or "\x00" in command:
        return None
    try:
        aliases: dict[str, str] = {}
        trees = bashlex.parse(command)
        script = "\n".join(_render(tree, command, aliases) for tree in trees)
    except (ValueError, NotImplementedError, RecursionError, bashlex.errors.ParsingError):
        return None
    if not script:
        return None
    # Ignore project-local executables and shell functions for read tools.
    return "PATH=/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin\n" + script
