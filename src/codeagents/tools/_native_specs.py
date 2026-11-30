"""Native tool specifications: descriptions and parameter schemas.

Single source of truth for what the model sees. Lives in code so the
description that appears in the OpenAI ``tools`` payload is exactly
what the file says — no TOML side-loading. The permission set here is
the one the tool runs with: :mod:`codeagents.tools.native_code` attaches
handlers to these specs by name and carries no descriptions of its own.

Generated once during the Stage-2 refactor from the legacy
``config/tools.toml``. Edit this file directly going forward.
"""

from __future__ import annotations

from typing import Any

from codeagents.core.permissions import Permission
from codeagents.stores.plan import MAX_PLAN_STEPS
from codeagents.tools._registry import ParamSpec, ToolSpec


def _object_schema(
    properties: dict[str, Any], *, required: list[str] | None = None
) -> dict[str, Any]:
    schema: dict[str, Any] = {'type': 'object', 'properties': properties}
    if required is not None:
        schema['required'] = required
    schema['additionalProperties'] = False
    return schema


# Plan tools nest objects/arrays, so they declare a full JSON schema
# (``mcp_input_schema``) instead of flat ParamSpecs. Without it the agent's
# argument validator derives the allowed set from ``params`` (empty) and
# rejects every call as "extra args".
_PLAN_STEP_SCHEMA = _object_schema(
    {
        'title': {
            'type': 'string',
            'description': 'Short verb-led step title (≤ 8 words).',
        },
        'detail': {
            'type': 'string',
            'description': "What to do, files involved, what 'done' looks like.",
        },
    },
    required=['title'],
)


def _native(
    *,
    name: str,
    description: str,
    permission: Permission = Permission.READ_ONLY,
    params: tuple[ParamSpec, ...] = (),
    mcp_input_schema: dict[str, Any] | None = None,
) -> ToolSpec:
    return ToolSpec(
        name=name,
        kind='native',
        permission=permission,
        description=description,
        params=params,
        mcp_input_schema=mcp_input_schema,
    )


def _param(
    name: str,
    description: str,
    *,
    type: str = 'string',
    required: bool = True,
    enum: tuple[str, ...] | None = None,
    items: dict[str, Any] | None = None,
) -> ParamSpec:
    return ParamSpec(
        name=name, description=description, type=type, required=required, enum=enum, items=items
    )


_LSP_PATH = _param('path', 'Workspace-relative file path')
_LSP_POSITION_PARAMS = (
    _LSP_PATH,
    _param('line', '1-based line of the symbol', type='integer'),
    _param('character', '1-based column (default 1)', type='integer', required=False),
)
_SESSION_TARGET = _param('chat_id', 'Target session id (from list_sessions).')


NATIVE_TOOL_SPECS: tuple[ToolSpec, ...] = (
    _native(
        name='read_file',
        description='Read numbered UTF-8 lines. To edit, select the intended lines with offset, limit and for_edit=true. Pass the returned selection_id to edit_file.\n\nExample: read_file {"path":"src/app.py","offset":10,"limit":3,"for_edit":true}',
        params=(
            _param('path', 'Relative path to the file in the workspace'),
            _param(
                'offset', 'Starting line number (1-based). Default: 1',
                type='integer', required=False,
            ),
            _param(
                'limit', 'Maximum number of lines to return. Default: 200',
                type='integer', required=False,
            ),
            _param(
                'for_edit', 'Return a selection_id for these whole lines. Default: false.',
                type='boolean', required=False,
            ),
        ),
    ),
    _native(
        name='pwd',
        description="Print the agent's current working directory and the workspace trust boundary.\n\nReturns: cwd (where relative paths resolve), workspace_root (write boundary), and read_only (true when cwd has cd-ed outside workspace_root). Use this to confirm context before running file or shell tools.\n\nExample: pwd {}",
    ),
    _native(
        name='cd',
        description='Change cwd. May leave workspace_root (then agent goes read-only). Trust boundary unchanged — use change_workspace to switch projects.\n\nExample: cd {"path":"src/codeagents"}',
        params=(
            _param(
                'path',
                'Target directory. Relative paths resolve against the current cwd; ~ and absolute paths are also accepted.',
            ),
        ),
    ),
    _native(
        name='change_workspace',
        permission=Permission.WORKSPACE_WRITE,
        description='Switch the workspace trust boundary to a new directory (resets approvals). Requires user confirmation. For temporary navigation prefer cd.\n\nExample: change_workspace {"path":"~/code/new-project"}',
        params=(
            _param(
                'path',
                'Absolute or ~-relative path to the new workspace root. Created if missing.',
            ),
        ),
    ),
    _native(
        name='ls',
        description='List files and directories like the shell command `ls`, but safely scoped to the workspace. Use it to inspect a directory without running arbitrary shell.\n\nExample: ls {"path":"src","long":true}\nExample: ls {"path":".","all":true,"max_results":50}',
        params=(
            _param('path', 'Relative path to list. Default: current directory', required=False),
            _param('all', 'Show hidden files. Default: false', type='boolean', required=False),
            _param('long', 'Show type and size. Default: false', type='boolean', required=False),
            _param(
                'max_results', 'Maximum entries to return. Default: 200',
                type='integer', required=False,
            ),
        ),
    ),
    _native(
        name='grep',
        description='Search text like `grep`/`rg` inside the workspace. Use this for exact names, errors, imports, config keys, and symbols.\n\nExample: grep {"query":"PermissionPolicy","path":"src/codeagents"}\nExample: grep {"query":"flake8","path":".","ignore_case":true,"max_count":20}',
        params=(
            _param('query', 'Search string or regex pattern'),
            _param(
                'path', 'Relative file or directory to search. Default: current directory',
                required=False,
            ),
            _param(
                'ignore_case', 'Case-insensitive search. Default: false',
                type='boolean', required=False,
            ),
            _param(
                'max_count', 'Maximum matches per searched file. Default: 100',
                type='integer', required=False,
            ),
        ),
    ),
    _native(
        name='web_search',
        permission=Permission.NETWORK,
        description='Search the web. Bundle independent queries with additional_queries for parallel search. A single query returns results (title, URL, snippet, date); a batch returns searches in query order. Set time_range for recent events. Fetch the best sources with web_fetch.\n\nExample: web_search {"query":"SFML input","additional_queries":["SFML events"]}',
        mcp_input_schema=_object_schema(
            {
                'query': {'type': 'string', 'description': 'Search query; supports site:domain.'},
                'additional_queries': {'type': 'array', 'maxItems': 7, 'items': {'type': 'string'}},
                'limit': {'type': 'integer', 'description': 'Results per query (default 5, or 3 in a batch; max 20).'},
                'provider': {'type': 'string', 'enum': [
                    'auto', 'searxng', 'brave', 'ollama', 'yandex', 'tavily',
                    'duckduckgo', 'jina', 'rambler_proxy', 'gigachat',
                ]},
                'language': {'type': 'string', 'description': 'Language code, e.g. en or ru.'},
                'time_range': {'type': 'string', 'enum': ['day', 'week', 'month', 'year']},
            },
            required=['query'],
        ),
    ),
    _native(
        name='web_fetch',
        permission=Permission.NETWORK,
        description='Fetch main content as markdown. With additional_urls, read pages concurrently and share max_chars across their excerpts; returns {pages: [...]} in input order. Returns {title, markdown, truncated, links (<= 10), published?}; markdown is capped by max_chars (default 8000). Use for docs, GitHub pages, articles; follow links[].url to navigate. PDF URLs are routed through read_pdf (for papers prefer read_pdf with find). Example: web_fetch {"url": "https://docs.python.org/3/library/venv.html", "max_chars": 4000}',
        mcp_input_schema=_object_schema(
            {
                'url': {
                    'type': 'string',
                    'description': 'Absolute URL (https:// or http://) of the page to fetch.',
                },
                'additional_urls': {'type': 'array', 'maxItems': 7, 'items': {'type': 'string'}},
                'max_chars': {
                    'type': 'integer',
                    'description': 'Cap on returned markdown length (default 8000).',
                },
                'provider': {
                    'type': 'string',
                    'enum': ['auto', 'jina', 'direct', 'ollama'],
                    'description': 'auto (default): download on this machine; a cloud reader only for pages that need JavaScript. direct: never use the cloud.',
                },
                'include_html': {
                    'type': 'boolean',
                    'description': 'Also return raw_html (capped by max_chars). Default false.',
                },
            },
            required=['url'],
        ),
    ),
    _native(
        name='paper_search',
        permission=Permission.NETWORK,
        description='Find scientific papers (merged, deduped). Default source=all: arXiv + Semantic Scholar (+ OpenAlex when keyed). Other sources: crossref (journals, DOIs), europepmc (biomedicine; pmcid = open full text), hf_daily (Hugging Face daily AI papers; query optional, date=YYYY-MM-DD). Returns compact results: title, authors, year, venue, citations, abstract (<= 600 chars), arxiv_id or doi, pdf_url, url. Use sort="date" for recent work and year_from to filter by year. Then read a paper in pieces: read_pdf {"url": <arxiv_id, pmcid or pdf_url>, "find": "Results"}.\n\nExample: paper_search {"query":"dexterous manipulation","limit":5,"sort":"date","year_from":2025}\nExample: paper_search {"query":"CRISPR off-target","source":"europepmc"}\nExample: paper_search {"query":"robot","source":"hf_daily","date":"2026-10-09"}',
        params=(
            _param(
                'query',
                'Topic keywords, e.g. "dexterous manipulation tactile". arXiv field syntax (ti:, au:, cat:cs.RO) also works. Optional for source=hf_daily.',
            ),
            _param(
                'limit', 'Maximum number of papers. Default: 8, max: 20',
                type='integer', required=False,
            ),
            _param(
                'source', 'Where to search. Default: all',
                required=False,
                enum=('all', 'arxiv', 'semantic_scholar', 'openalex', 'crossref', 'europepmc', 'hf_daily'),
            ),
            _param(
                'year_from', 'Only papers published in this year or later, e.g. 2024',
                type='integer', required=False,
            ),
            _param(
                'sort', 'relevance (default) or date (newest first)',
                required=False,
                enum=('relevance', 'date'),
            ),
            _param('date', 'Day for source=hf_daily, YYYY-MM-DD (default: today)', required=False),
        ),
    ),
    _native(
        name='rm',
        permission=Permission.SHELL_DANGEROUS,
        description='Delete a file or directory inside the current workspace by moving it to the Trash (recoverable). The bash tool refuses any command containing rm — this is the only path to delete. Always requires user confirmation. Use recursive=true for dirs.\n\nExample: rm {"path":"old_file.py"}\nExample: rm {"path":"build_output","recursive":true}\nExample: rm {"path":"maybe_missing.tmp","force":true}',
        params=(
            _param(
                'path',
                'Relative path inside the current workspace to delete. Absolute paths and paths escaping the workspace are rejected.',
            ),
            _param(
                'recursive',
                'Required to remove directories. Default: false. Keep false when deleting a normal file.',
                type='boolean',
                required=False,
            ),
            _param(
                'force',
                'If true, missing paths return status=missing instead of an error. Default: false.',
                type='boolean',
                required=False,
            ),
        ),
    ),
    _native(
        name='write_file',
        permission=Permission.WORKSPACE_WRITE,
        description=(
            'Create or replace a whole file. Relative paths use cwd. Use ./ or an absolute path to '
            'choose a target. On a collision, pass the chosen absolute path and draft_id instead of content. '
            'Returns LSP diagnostics.\nExample: write_file {"path":"notes.md","content":"# Notes\\n"}'
            '\nExample: write_file {"path":"/project/notes.md","draft_id":"<id returned by write_file>"}'
        ),
        params=(
            _param('path', 'Relative path to write'),
            _param('content', 'Complete file content; omit when using draft_id', required=False),
            _param(
                'draft_id', 'Saved write draft id; select a returned absolute path',
                required=False,
            ),
        ),
    ),
    _native(
        name='edit_file',
        permission=Permission.WORKSPACE_WRITE,
        description=(
            'Replace a unique substring already read using old_text and new_text. '
            'For repeated text, replace a selected range using its exact selection_id and new_text. '
            'For several line edits, supply edits against the same source snapshot. Returns a diff and available diagnostics.'
            '\nExample: edit_file {"path":"README.md","old_text":"old title","new_text":"new title"}'
            '\nExample: edit_file {"path":"src/app.py","selection_id":"<copied from read_file>","new_text":"    return True"}'
            '\nExample: edit_file {"path":"a.py","edits":[{"line":1,"old_lines":["x=1"],"new_lines":["x=2"]}]}'
        ),
        params=(
            _param('path', 'Relative path to the file'),
            _param(
                'selection_id',
                'Copy verbatim from read_file(for_edit=true) or current_selection. Changing any character invalidates it.',
                required=False,
            ),
            _param(
                'edits',
                'Edits against the original numbered file. Match old_lines exactly. Supply each source line as one string without its newline.',
                type='array',
                items=_object_schema(
                    {
                        'line': {'type': 'integer', 'minimum': 1},
                        'old_lines': {'type': 'array', 'items': {'type': 'string'}},
                        'new_lines': {'type': 'array', 'items': {'type': 'string'}},
                    },
                    required=['line', 'old_lines', 'new_lines'],
                ),
                required=False,
            ),
            _param(
                'old_text', 'Unique exact substring to replace when no selection_id is supplied.',
                required=False,
            ),
            _param(
                'new_text',
                'Replacement text without line numbers. For a selection, the final line ending is preserved. Empty deletes.',
                required=False,
            ),
        ),
    ),
    _native(
        name='bash',
        permission=Permission.SHELL_DANGEROUS,
        description='Run a bash command in the current directory and return exit_code, stdout, stderr and the resulting cwd. `cd` inside the command persists for later calls, like a terminal. Use it to build, run tests, run scripts, check syntax (node --check, python -m py_compile), git, etc. Foreground commands are killed at the timeout: start servers and watchers with background=true (returns a process id; manage it with the process tool). Commands containing `rm` are refused — use the rm tool. Runs in a sandbox: files can be written only in the workspace, temp dirs and package caches. Example: bash {"command": "node --check game.js && ls -la"}\nExample: bash {"command": "python3 -m http.server 8000", "background": true}',
        params=(
            _param('command', 'Bash command line to execute.'),
            _param(
                'sandbox',
                'Set false only after a run failed because of the sandbox and the write outside the workspace is needed; the user must approve it.',
                type='boolean',
                required=False,
            ),
            _param(
                'timeout', 'Seconds before the command is killed (default 120, max 1800).',
                type='integer', required=False,
            ),
            _param('cwd', 'Directory to run in (default: current directory).', required=False),
            _param(
                'background', 'Run in the background (dev servers); output goes to a log file.',
                type='boolean', required=False,
            ),
        ),
    ),
    _native(
        name='glob_files',
        description='Find files matching a glob pattern. Use this to locate files by name, extension, or directory pattern.\n\nExample: glob_files {"pattern":"**/*.py","max_results":100}\nExample: glob_files {"pattern":"tests/test_*.py"}',
        params=(
            _param('pattern', "Glob pattern, e.g. '**/*.py', 'src/**/*.rs', '*.toml'"),
            _param(
                'max_results', 'Maximum number of results. Default: 100',
                type='integer', required=False,
            ),
        ),
    ),
    _native(
        name='search_code',
        description="Semantic+lexical code search over the indexed workspace. Use for plain-English queries ('where do we encrypt passwords'); for exact strings prefer grep. Params: query (required), k=8, scope='workspace'|'current_dir'.",
        mcp_input_schema=_object_schema(
            {
                'query': {
                    'type': 'string',
                    'description': 'Plain-language description or symbol name to search for.',
                },
                'k': {
                    'type': 'integer',
                    'description': 'Maximum number of results (default 8, capped at 50).',
                },
                'scope': {
                    'type': 'string',
                    'enum': ['workspace', 'current_dir'],
                    'description': "Restrict search to the agent's cwd subtree.",
                },
            },
            required=['query'],
        ),
    ),
    _native(
        name='recall_chat',
        description='Semantic recall of earlier messages from the *current* chat. Use when the user references something you no longer have in context. Per-chat only. Returns hits sorted by relevance. Params: query (required), k=5.',
        mcp_input_schema=_object_schema(
            {
                'query': {
                    'type': 'string',
                    'description': 'What you want to remember (plain English).',
                },
                'k': {
                    'type': 'integer',
                    'description': 'Number of recall hits (default 5, max 20).',
                },
            },
            required=['query'],
        ),
    ),
    # Agent and Plan share these tools. The running mode scopes their records.
    _native(
        name='create_plan',
        description='Save working steps in Agent mode or a formal plan in Plan mode (7 steps maximum). Returns plan_id for patch_plan and mark_step.',
        mcp_input_schema=_object_schema(
            {
                'title': {
                    'type': 'string',
                    'description': "Plan title, ≤ 60 chars (e.g. 'Add SQLite audit log').",
                },
                'summary': {
                    'type': 'string',
                    'description': (
                        'Optional one-sentence goal.'
                    ),
                },
                'steps': {
                    'type': 'array',
                    'description': 'Ordered list of {title, detail} objects (≥ 1 step).',
                    'items': _PLAN_STEP_SCHEMA,
                    'maxItems': MAX_PLAN_STEPS,
                    'minItems': 1,
                },
            },
            required=['title', 'steps'],
        ),
    ),
    _native(
        name='patch_plan',
        description='Revise the current checklist or plan when the request or findings change. Set at least one of title, summary, or steps.',
        mcp_input_schema=_object_schema(
            {
                'plan_id': {'type': 'string', 'description': 'Plan id to edit.'},
                'title': {'type': 'string', 'description': 'New plan title.'},
                'summary': {'type': 'string', 'description': 'New plan summary.'},
                'steps': {
                    'type': 'array',
                    'description': 'Full replacement in the desired order. Omit removed steps. An empty list clears an Agent checklist. Progress follows the previous step number or a matching title.',
                    'items': {
                        **_PLAN_STEP_SCHEMA,
                        'properties': {
                            **_PLAN_STEP_SCHEMA['properties'],
                            'previous_step_n': {
                                'type': 'integer',
                                'minimum': 1,
                                'description': 'Previous 1-based step number. Use to keep its progress and note when renaming or reordering it.',
                            },
                        },
                    },
                    'maxItems': MAX_PLAN_STEPS,
                },
            },
            required=['plan_id'],
        ),
    ),
    _native(
        name='mark_step',
        description="Update one checklist or plan step's status. In Agent mode, use pending to reopen work that needs doing again.",
        mcp_input_schema=_object_schema(
            {
                'plan_id': {'type': 'string', 'description': 'Plan id.'},
                'step_n': {'type': 'integer', 'description': '1-based step index.'},
                'status': {
                    'type': 'string',
                    'enum': ['pending', 'in_progress', 'done', 'skipped'],
                    'description': 'New step status.',
                },
                'note': {
                    'type': 'string',
                    'description': 'Optional short freeform note shown under the step.',
                },
            },
            required=['plan_id', 'step_n', 'status'],
        ),
    ),
    _native(
        name='list_plans',
        description='Find saved working steps in Agent mode or formal plans in Plan mode for this chat. Includes the plan_id and progress.',
        mcp_input_schema=_object_schema(
            {
                'status': {
                    'type': 'string',
                    'enum': ['active', 'draft', 'building', 'completed', 'rejected', 'all'],
                    'description': "Optional status filter (default 'all').",
                },
            },
        ),
    ),
    # Inter-session tools (Sessions API v2): see/message the other chats of
    # this project. send_to_session is PROPOSE (never needs confirmation)
    # and therefore hidden in read-only ask mode.
    _native(
        name='list_sessions',
        description='List the other chat sessions (agents) of this project: chat_id, title, status (idle/running/awaiting_approval/error), mode and a preview of the last message. Params: none.',
    ),
    _native(
        name='read_session',
        description='Read the last messages (text only) of another session of this project, e.g. to see what it found or decided. Params: chat_id (required, from list_sessions), last_n=6.',
        params=(
            _SESSION_TARGET,
            _param(
                'last_n', 'How many of the latest messages to return (default 6, max 30).',
                type='integer', required=False,
            ),
        ),
    ),
    _native(
        name='send_to_session',
        permission=Permission.PROPOSE,
        description="Send a message to another session of this project. It lands in that session's inbox and is shown to its agent as a user message at the start of its next run. start=true also starts that run right away when the session is idle and its mode allows no more than yours. Params: chat_id (required), message (required), start=false.",
        params=(
            _SESSION_TARGET,
            _param('message', 'What to tell the other session.'),
            _param(
                'start', 'Start a run in the target now if it is idle (default false).',
                type='boolean', required=False,
            ),
        ),
    ),
    _native(
        name='lsp_definition',
        description='Jump to the definition of a symbol via LSP. Pass the file and a 1-based position (line, character). Returns up to a few `locations`, each with a 5-line snippet around the definition so you can see the signature without an extra `read_file`.\n\nExample: lsp_definition {"path":"src/codeagents/agent.py","line":135,"character":9}',
        params=_LSP_POSITION_PARAMS,
    ),
    _native(
        name='lsp_references',
        description='Find all references to a symbol via LSP. Returns up to `limit` references, each with a 1-line snippet. Set `include_declaration=true` to also include the definition site.\n\nExample: lsp_references {"path":"src/codeagents/agent.py","line":135,"character":9,"include_declaration":false,"limit":20}',
        params=(
            _LSP_PATH,
            _param('line', '1-based line', type='integer'),
            _param('character', '1-based column (default 1)', type='integer', required=False),
            _param(
                'include_declaration', 'Include the declaration site (default false)',
                type='boolean', required=False,
            ),
            _param(
                'limit', 'Cap on returned references (default 50)',
                type='integer', required=False,
            ),
        ),
    ),
    _native(
        name='lsp_hover',
        description='Get type information and docstring for a symbol via LSP hover. Returns a markdown string. Cheap way to check signatures before editing.\n\nExample: lsp_hover {"path":"src/codeagents/agent.py","line":135,"character":9}',
        params=(
            _LSP_PATH,
            _param('line', '1-based line', type='integer'),
            _param('character', '1-based column (default 1)', type='integer', required=False),
        ),
    ),
    _native(
        name='lsp_workspace_symbol',
        description='Search for symbols across the workspace via LSP `workspace/symbol`. Pass a substring; returns up to `limit` matches with file/line. Use this when you know a name but not where it lives.\n\nExample: lsp_workspace_symbol {"query":"AgentCore","limit":20}',
        params=(
            _param('query', 'Substring of the symbol name'),
            _param('limit', 'Cap on returned symbols (default 50)', type='integer', required=False),
        ),
    ),
    _native(
        name='lsp_diagnostics',
        description='Run the LSP server over a file and return current diagnostics (errors/warnings/hints) without modifying it. Useful for a one-off lint check.\n\nExample: lsp_diagnostics {"path":"src/codeagents/agent.py"}',
        params=(
            _LSP_PATH,
        ),
    ),
    _native(
        name='code_context',
        description='One-shot context bundle for a code target. Combines LSP precision (definition + references + hover + diagnostics) with semantic neighbors from the embedding index, plus the nearest tests touching the same file. Use this when you want \"everything I need to safely change X\" in a single call.\n\n`target` accepts: `path:line:col` for a point in code, `path` for a whole-file overview, or a bare symbol name (used for `workspace/symbol`).\n\nExample: code_context {"target":"src/codeagents/agent.py:135:9"}\nExample: code_context {"target":"AgentCore"}\nExample: code_context {"target":"src/codeagents/agent.py","include_tests":false,"include_rag":true,"k":3}',
        params=(
            _param('target', '`path`, `path:line:col`, or a symbol name'),
            _param(
                'include_rag', 'Include semantic neighbors from the embedding index (default true)',
                type='boolean', required=False,
            ),
            _param(
                'include_tests', 'Include nearest tests touching the same file (default true)',
                type='boolean', required=False,
            ),
            _param(
                'k', 'Cap on rag_neighbors / nearest_tests (default 5)',
                type='integer', required=False,
            ),
        ),
    ),
)

__all__ = ['NATIVE_TOOL_SPECS']
