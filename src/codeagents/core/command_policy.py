"""Shell-command rules for approvals: destructive commands and remember patterns.

* :func:`destructive_reason` flags commands that delete or discard data
  (``find -delete``, ``git clean -f``, ``shutil.rmtree`` in ``python -c``,
  ``rsync --delete`` …). They always need a fresh approval, whatever the
  policy or earlier "remember" decisions say.
* "Remember" approvals are keyed on the exact command or on a pattern the
  user approved: literal argv tokens followed by an optional ``*`` that
  matches any further arguments (``python3 -m pytest *``). Approving
  ``python3`` once must not allow arbitrary code, so a pattern needs at
  least two literal tokens and may not end on a flag that takes code
  (``python3 -c *``, ``node -e *``) — except for a few read-only programs
  (``ls *``, ``cat *``).

Only commands without shell syntax (pipes, ``;``, ``$()``, redirects…) can
be matched by a remembered approval; the orchestrator checks that first.
"""

from __future__ import annotations

import re
import shlex
from pathlib import PurePath

# ``git`` plus global options (``-C dir``, ``-c k=v``, ``--no-pager``).
_GIT = r"\bgit\s+(?:-{1,2}[\w-]+(?:[= ][^\s-]\S*)?\s+)*"

# (regex, human reason). Searched over the raw command line.
_DESTRUCTIVE: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rx), reason)
    for rx, reason in (
        (r"\bfind\b[^\n;|&]*\s-(?:delete|exec(?:dir)?\s+\S*\b(?:rm|unlink|shred)\b)", "find that deletes files"),
        (r"(?:^|[\s;&|`(/\\])(?:rmdir|unlink|shred|srm)(?:\s|$)", "file deletion command"),
        (_GIT + r"clean\b[^\n;|&]*\s-\w*[fdxX]", "git clean (deletes untracked files)"),
        (_GIT + r"reset\b[^\n;|&]*--hard", "git reset --hard (discards changes)"),
        (_GIT + r"checkout\b[^\n;|&]*\s(?:--\s|\.(?:\s|$)|-f\b)", "git checkout that discards changes"),
        (_GIT + r"restore\b", "git restore (discards changes)"),
        (_GIT + r"stash\s+(?:drop|clear)\b", "git stash drop/clear"),
        (_GIT + r"branch\s+[^\n;|&]*-D\b", "git branch -D"),
        (_GIT + r"push\b[^\n;|&]*(?:--force|\s-f\b|--delete|\s:\S)", "git force-push / remote delete"),
        (_GIT + r"(?:filter-branch|filter-repo)\b", "git history rewrite"),
        (_GIT + r"rm\b", "git rm"),
        (r"\brsync\b[^\n;|&]*--delete", "rsync --delete"),
        (r"\bdd\b[^\n;|&]*\bof=", "dd writing to a file or device"),
        (r"\b(?:mkfs(?:\.\w+)?|newfs\w*|diskutil\s+(?:erase\w*|partition\w*|zero\w*|secureErase))\b", "disk formatting"),
        (r"\btruncate\b[^\n;|&]*\s-s\s*0\b", "truncate to zero"),
        (r"\bshutil\.rmtree\b|\bos\.(?:remove|unlink|rmdir|removedirs)\s*\(|\.(?:unlink|rmdir)\s*\(\s*(?:missing_ok\s*=\s*\w+\s*)?\)", "code that deletes files"),
        (r"\.(?:rmSync|rmdirSync|unlinkSync)\s*\(|\b(?:fs|fsPromises|promises)\.(?:rm|rmdir|unlink)\s*\(|\brimraf\b|\bdel-cli\b", "code that deletes files"),
        (r"\bFileUtils\.(?:rm|rm_r|rm_rf|remove_dir)\b|\bFile\.delete\b|\bperl\b[^\n]*\b(?:unlink|rmtree)\b", "code that deletes files"),
        (r"\bxargs\b[^\n;|&]*\b(?:unlink|shred)\b", "xargs deleting files"),
    )
)
# Plain ``rm`` (any spelling: ``/bin/rm``, ``\rm``, ``sudo rm``, ``xargs rm``)
# is refused outright by the bash tool: deletions go through the rm tool,
# which moves files to the Trash.
RM_COMMAND_RE = re.compile(
    r"(?:^|[\s;&|`(])(?:sudo\s+)?(?:\\|/(?:usr/)?bin/|command\s+|exec\s+|env\s+)?"
    r"['\"]?rm['\"]?(?:\s|$)"
)

# Programs whose whole command line may be remembered as ``prog *``.
READ_ONLY_PROGRAMS = frozenset(
    {
        "ls", "pwd", "cat", "head", "tail", "wc", "grep", "rg", "echo", "which",
        "file", "stat", "du", "df", "tree", "diff", "date", "whoami", "uname",
    }
)
# Interpreters / shells: a remembered pattern must pin what they run.
INTERPRETERS = frozenset(
    {
        "python", "python3", "node", "deno", "bun", "ruby", "perl", "php", "lua",
        "bash", "sh", "zsh", "fish", "osascript", "Rscript", "julia", "pwsh",
    }
)
# Flags after which the next argument is code or a module to run.
_CODE_FLAGS = frozenset(
    {"-c", "-e", "-m", "-E", "-p", "-r", "-x", "--eval", "--print", "--require", "--import", "--exec"}
)
# Sub-commands that run an arbitrary command given next (``npm exec foo``).
_RUNNER_SUBCOMMANDS = frozenset({"run", "exec", "x", "dlx"})
_SUBCOMMAND_TOOLS = frozenset(
    {
        "git", "npm", "pnpm", "yarn", "bun", "cargo", "go", "uv", "pip", "pip3",
        "poetry", "conda", "mamba", "make", "docker", "brew", "swift", "npx",
        "dotnet", "mvn", "gradle", "rustup", "gh",
    }
)


def destructive_reason(command: str) -> str | None:
    """Why ``command`` looks destructive (deletes/discards data), or None."""
    for pattern, reason in _DESTRUCTIVE:
        if pattern.search(command):
            return reason
    return None


def program_name(argv0: str) -> str:
    name = PurePath(argv0).name
    # python3.12 -> python3, so the interpreter rules still apply.
    return re.sub(r"(?<=[a-z])(\d+)\.\d+$", r"\1", name)


def canonical_command(argv: list[str]) -> str:
    return shlex.join(argv)


def parse_pattern(pattern: str) -> tuple[list[str], bool] | None:
    """``(literal tokens, trailing wildcard)``, or None if unparsable."""
    try:
        tokens = shlex.split(pattern)
    except ValueError:
        return None
    if not tokens:
        return None
    wildcard = tokens[-1] == "*"
    literal = tokens[:-1] if wildcard else tokens
    if not literal or any("*" in tok for tok in literal):
        return None
    return literal, wildcard


def pattern_problem(pattern: str) -> str | None:
    """Why ``pattern`` is too broad to remember, or None when acceptable."""
    parsed = parse_pattern(pattern)
    if parsed is None:
        return "patterns are literal arguments with an optional trailing '*'"
    literal, wildcard = parsed
    if not wildcard:
        return None
    prog = program_name(literal[0])
    if "/" in literal[0]:
        return "use the bare program name, not a path"
    if len(literal) == 1 and prog not in READ_ONLY_PROGRAMS:
        return f"'{prog} *' would allow any {prog} command; pin a sub-command or module"
    if literal[-1] in _CODE_FLAGS:
        return f"'{' '.join(literal)} *' would allow arbitrary code"
    if prog in _SUBCOMMAND_TOOLS and len(literal) == 2 and literal[1] in _RUNNER_SUBCOMMANDS:
        return f"'{' '.join(literal)} *' would allow any command; pin what it runs"
    return None


def pattern_matches(pattern: str, argv: list[str]) -> bool:
    parsed = parse_pattern(pattern)
    if parsed is None or not argv:
        return False
    literal, wildcard = parsed
    if wildcard:
        return argv[: len(literal)] == literal
    return argv == literal


def suggest_pattern(argv: list[str]) -> str | None:
    """A pattern worth offering for "remember", or None (exact only).

    ``python3 -m pytest tests -q`` -> ``python3 -m pytest *``;
    ``npm run build`` -> ``npm run build *``; ``git status`` -> ``git status *``;
    ``node --check game.js`` -> ``node --check *``; ``ls -la src`` -> ``ls *``.
    Never ``python3 *``, ``python3 -c *`` or ``npm exec *``.
    """
    if not argv or "/" in argv[0]:
        return None
    prog = program_name(argv[0])
    literal: list[str] | None = None
    if prog in READ_ONLY_PROGRAMS:
        literal = [argv[0]]
    elif prog in INTERPRETERS:
        if prog.startswith("python") and len(argv) >= 3 and argv[1] == "-m":
            literal = argv[:3]
        elif prog == "node" and len(argv) >= 2 and argv[1] in {"--check", "--test"}:
            literal = argv[:2]
    elif prog in _SUBCOMMAND_TOOLS and len(argv) >= 2 and not argv[1].startswith("-"):
        if argv[1] in _RUNNER_SUBCOMMANDS:
            if len(argv) >= 3 and not argv[2].startswith("-"):
                literal = argv[:3]
        else:
            literal = argv[:2]
    if literal is None:
        return None
    pattern = shlex.join(literal) + " *"
    return pattern if pattern_problem(pattern) is None else None


__all__ = [
    "INTERPRETERS",
    "READ_ONLY_PROGRAMS",
    "RM_COMMAND_RE",
    "canonical_command",
    "destructive_reason",
    "parse_pattern",
    "pattern_matches",
    "pattern_problem",
    "program_name",
    "suggest_pattern",
]
