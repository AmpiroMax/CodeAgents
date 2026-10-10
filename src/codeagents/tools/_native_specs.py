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

from codeagents.core.permissions import Permission
from codeagents.tools._registry import ParamSpec, ToolSpec

# Plan tools nest objects/arrays, so they declare a full JSON schema
# (``mcp_input_schema``) instead of flat ParamSpecs. Without it the agent's
# argument validator derives the allowed set from ``params`` (empty) and
# rejects every call as "extra args".
_PLAN_STEP_SCHEMA = {
    'type': 'object',
    'properties': {
        'title': {
            'type': 'string',
            'description': 'Short verb-led step title (≤ 8 words).',
        },
        'detail': {
            'type': 'string',
            'description': "What to do, files involved, what 'done' looks like.",
        },
    },
    'required': ['title', 'detail'],
    'additionalProperties': False,
}


NATIVE_TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name='read_file',
        kind='native',
        permission=Permission('read_only'),
        description='Read a UTF-8 text file from the current workspace and return numbered lines. Use this before editing so you can quote exact context and line numbers.\n\nExample: read_file {"path":"src/codeagents/agent.py","offset":1,"limit":80}\nExample: read_file {"path":"README.md"}',
        params=(
            ParamSpec(
                name='path',
                type='string',
                description='Relative path to the file in the workspace',
                required=True,
            ),
            ParamSpec(
                name='offset',
                type='integer',
                description='Starting line number (1-based). Default: 1',
                required=False,
            ),
            ParamSpec(
                name='limit',
                type='integer',
                description='Maximum number of lines to return. Default: 200',
                required=False,
            ),
        ),
    ),
    ToolSpec(
        name='pwd',
        kind='native',
        permission=Permission('read_only'),
        description="Print the agent's current working directory and the workspace trust boundary.\n\nReturns: cwd (where relative paths resolve), workspace_root (write boundary), and read_only (true when cwd has cd-ed outside workspace_root). Use this to confirm context before running file or shell tools.\n\nExample: pwd {}",
    ),
    ToolSpec(
        name='cd',
        kind='native',
        permission=Permission('read_only'),
        description='Change cwd. May leave workspace_root (then agent goes read-only). Trust boundary unchanged — use change_workspace to switch projects.\n\nExample: cd {"path":"src/codeagents"}',
        params=(
            ParamSpec(
                name='path',
                type='string',
                description='Target directory. Relative paths resolve against the current cwd; ~ and absolute paths are also accepted.',
                required=True,
            ),
        ),
    ),
    ToolSpec(
        name='change_workspace',
        kind='native',
        permission=Permission('workspace_write'),
        description='Switch the workspace trust boundary to a new directory (resets approvals). Requires user confirmation. For temporary navigation prefer cd.\n\nExample: change_workspace {"path":"~/code/new-project"}',
        params=(
            ParamSpec(
                name='path',
                type='string',
                description='Absolute or ~-relative path to the new workspace root. Created if missing.',
                required=True,
            ),
        ),
    ),
    ToolSpec(
        name='ls',
        kind='native',
        permission=Permission('read_only'),
        description='List files and directories like the shell command `ls`, but safely scoped to the workspace. Use it to inspect a directory without running arbitrary shell.\n\nExample: ls {"path":"src","long":true}\nExample: ls {"path":".","all":true,"max_results":50}',
        params=(
            ParamSpec(
                name='path',
                type='string',
                description='Relative path to list. Default: current directory',
                required=False,
            ),
            ParamSpec(
                name='all',
                type='boolean',
                description='Show hidden files. Default: false',
                required=False,
            ),
            ParamSpec(
                name='long',
                type='boolean',
                description='Show type and size. Default: false',
                required=False,
            ),
            ParamSpec(
                name='max_results',
                type='integer',
                description='Maximum entries to return. Default: 200',
                required=False,
            ),
        ),
    ),
    ToolSpec(
        name='grep',
        kind='native',
        permission=Permission('read_only'),
        description='Search text like `grep`/`rg` inside the workspace. Use this for exact names, errors, imports, config keys, and symbols.\n\nExample: grep {"query":"PermissionPolicy","path":"src/codeagents"}\nExample: grep {"query":"flake8","path":".","ignore_case":true,"max_count":20}',
        params=(
            ParamSpec(
                name='query',
                type='string',
                description='Search string or regex pattern',
                required=True,
            ),
            ParamSpec(
                name='path',
                type='string',
                description='Relative file or directory to search. Default: current directory',
                required=False,
            ),
            ParamSpec(
                name='ignore_case',
                type='boolean',
                description='Case-insensitive search. Default: false',
                required=False,
            ),
            ParamSpec(
                name='max_count',
                type='integer',
                description='Maximum matches per searched file. Default: 100',
                required=False,
            ),
        ),
    ),
    ToolSpec(
        name='web_search',
        kind='native',
        permission=Permission('network'),
        description='Web search. Returns {provider, results: [{title, url, snippet, published?}]} (snippets <= 300 chars; answer-style providers add a short `answer`). provider=auto uses the local SearXNG when it runs, then keyed providers (Brave, Ollama, Yandex, Tavily), then Jina, with retries and caching. For news, prices, releases and anything recent set time_range (day, week, month, year). Then web_fetch the 2-3 best URLs. For scientific papers use paper_search instead.\n\nExample: web_search {"query":"FastAPI dependency injection docs","limit":5}\nExample: web_search {"query":"новости робототехники","language":"ru","time_range":"week"}',
        params=(
            ParamSpec(
                name='query',
                type='string',
                description='Search query. Can include operators such as `site:docs.python.org`.',
                required=True,
            ),
            ParamSpec(
                name='limit',
                type='integer',
                description='Maximum number of results. Default: 5, max: 20',
                required=False,
            ),
            ParamSpec(
                name='provider',
                type='string',
                description='Search provider. Default: auto (uses whatever is configured)',
                required=False,
                enum=('auto', 'searxng', 'brave', 'ollama', 'yandex', 'tavily', 'jina', 'rambler_proxy', 'gigachat'),
            ),
            ParamSpec(
                name='language',
                type='string',
                description='Language code passed to providers when supported, e.g. en or ru',
                required=False,
            ),
            ParamSpec(
                name='time_range',
                type='string',
                description='Only results from the last day, week, month or year',
                required=False,
                enum=('day', 'week', 'month', 'year'),
            ),
        ),
    ),
    ToolSpec(
        name='web_fetch',
        kind='native',
        permission=Permission('network'),
        description='Fetch a web page as markdown of its main content. Returns {title, markdown, truncated, links (<= 10), published?}; markdown is capped by max_chars (default 8000). Use for docs, GitHub pages, articles; follow links[].url to navigate. PDF URLs are routed through read_pdf (for papers prefer read_pdf with find). Example: web_fetch {"url": "https://docs.python.org/3/library/venv.html", "max_chars": 4000}',
        mcp_input_schema={
            'type': 'object',
            'properties': {
                'url': {
                    'type': 'string',
                    'description': 'Absolute URL (https:// or http://) of the page to fetch.',
                },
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
            'required': ['url'],
            'additionalProperties': False,
        },
    ),
    ToolSpec(
        name='paper_search',
        kind='native',
        permission=Permission('network'),
        description='Find scientific papers (merged, deduped). Default source=all: arXiv + Semantic Scholar (+ OpenAlex when keyed). Other sources: crossref (journals, DOIs), europepmc (biomedicine; pmcid = open full text), hf_daily (Hugging Face daily AI papers; query optional, date=YYYY-MM-DD). Returns compact results: title, authors, year, venue, citations, abstract (<= 600 chars), arxiv_id or doi, pdf_url, url. Use sort="date" for recent work and year_from to filter by year. Then read a paper in pieces: read_pdf {"url": <arxiv_id, pmcid or pdf_url>, "find": "Results"}.\n\nExample: paper_search {"query":"dexterous manipulation","limit":5,"sort":"date","year_from":2025}\nExample: paper_search {"query":"CRISPR off-target","source":"europepmc"}\nExample: paper_search {"query":"robot","source":"hf_daily","date":"2026-10-09"}',
        params=(
            ParamSpec(
                name='query',
                type='string',
                description='Topic keywords, e.g. "dexterous manipulation tactile". arXiv field syntax (ti:, au:, cat:cs.RO) also works. Optional for source=hf_daily.',
                required=True,
            ),
            ParamSpec(
                name='limit',
                type='integer',
                description='Maximum number of papers. Default: 8, max: 20',
                required=False,
            ),
            ParamSpec(
                name='source',
                type='string',
                description='Where to search. Default: all',
                required=False,
                enum=('all', 'arxiv', 'semantic_scholar', 'openalex', 'crossref', 'europepmc', 'hf_daily'),
            ),
            ParamSpec(
                name='year_from',
                type='integer',
                description='Only papers published in this year or later, e.g. 2024',
                required=False,
            ),
            ParamSpec(
                name='sort',
                type='string',
                description='relevance (default) or date (newest first)',
                required=False,
                enum=('relevance', 'date'),
            ),
            ParamSpec(
                name='date',
                type='string',
                description='Day for source=hf_daily, YYYY-MM-DD (default: today)',
                required=False,
            ),
        ),
    ),
    ToolSpec(
        name='rm',
        kind='native',
        permission=Permission('shell_dangerous'),
        description='Delete a file or directory inside the current workspace by moving it to the Trash (recoverable). The bash tool refuses any command containing rm — this is the only path to delete. Always requires user confirmation. Use recursive=true for dirs.\n\nExample: rm {"path":"old_file.py"}\nExample: rm {"path":"build_output","recursive":true}\nExample: rm {"path":"maybe_missing.tmp","force":true}',
        params=(
            ParamSpec(
                name='path',
                type='string',
                description='Relative path inside the current workspace to delete. Absolute paths and paths escaping the workspace are rejected.',
                required=True,
            ),
            ParamSpec(
                name='recursive',
                type='boolean',
                description='Required to remove directories. Default: false. Keep false when deleting a normal file.',
                required=False,
            ),
            ParamSpec(
                name='force',
                type='boolean',
                description='If true, missing paths return status=missing instead of an error. Default: false.',
                required=False,
            ),
        ),
    ),
    ToolSpec(
        name='write_file',
        kind='native',
        permission=Permission('workspace_write'),
        description='Write full content to a file in the workspace. Creates parent directories and overwrites existing files. Use for new files or complete rewrites; for targeted changes prefer `edit_file`.\n\nParams: `path` (required) and `content` (required).\n\nReturns also `diagnostics: [...]` if a configured LSP server covers this file, so you can immediately spot type/import errors introduced by the write.\n\nExample: write_file {"path":"notes.md","content":"# Notes\\n"}\nExample: write_file {"path":"src/package/__init__.py","content":"# Package marker\\n"}',
        params=(
            ParamSpec(
                name='path',
                type='string',
                description='Relative path to write',
                required=True,
            ),
            ParamSpec(
                name='content',
                type='string',
                description='Complete file content to write',
                required=True,
            ),
        ),
    ),
    ToolSpec(
        name='edit_file',
        kind='native',
        permission=Permission('workspace_write'),
        description='Line-based edits to a file. Preferred: edits=[{line,old_lines,new_lines}]; line is 1-based in the original file, old_lines must match exactly, edits applied bottom-up. Legacy: old_text/new_text for a unique substring. Returns a unified diff.\n\nReturns also `diagnostics: [...]` if a configured LSP server covers this file, so you can verify the edit didn\'t break types/imports without an extra tool call.\n\nExample: edit_file {"path":"src/app.py","edits":[{"line":10,"old_lines":["def hello():"],"new_lines":["def hello(name: str):"]}]}\nExample: edit_file {"path":"README.md","old_text":"old title","new_text":"new title"}',
        params=(
            ParamSpec(
                name='path',
                type='string',
                description='Relative path to the file',
                required=True,
            ),
            ParamSpec(
                name='edits',
                type='array',
                description='Preferred. Array of edit objects. Each item: {line: int (1-based, in original file), old_lines: [string,...] (exact lines without newline), new_lines: [string,...] (replacement lines without newline)}. Example:\n[{"line": 10, "old_lines": ["def hello():", "    return \'world\'"], "new_lines": ["def hello(name: str):", "    return f\'hello {name}\'"]}]',
                required=False,
            ),
            ParamSpec(
                name='old_text',
                type='string',
                description='Legacy: exact text to find and replace (must be unique in the file). Prefer `edits` for new calls.',
                required=False,
            ),
            ParamSpec(
                name='new_text',
                type='string',
                description='Legacy: replacement text. Required when old_text is used.',
                required=False,
            ),
        ),
    ),
    ToolSpec(
        name='bash',
        kind='native',
        permission=Permission('shell_dangerous'),
        description='Run a bash command in the current directory and return exit_code, stdout, stderr and the resulting cwd. `cd` inside the command persists for later calls, like a terminal. Use it to build, run tests, run scripts, check syntax (node --check, python -m py_compile), git, etc. Foreground commands are killed at the timeout: start servers and watchers with background=true (returns a process id; manage it with the process tool). Commands containing `rm` are refused — use the rm tool. Runs in a sandbox: files can be written only in the workspace, temp dirs and package caches. Example: bash {"command": "node --check game.js && ls -la"}\nExample: bash {"command": "python3 -m http.server 8000", "background": true}',
        params=(
            ParamSpec(
                name='command',
                type='string',
                description='Bash command line to execute.',
                required=True,
            ),
            ParamSpec(
                name='sandbox',
                type='boolean',
                description='Set false only after a run failed because of the sandbox and the write outside the workspace is needed; the user must approve it.',
                required=False,
            ),
            ParamSpec(
                name='timeout',
                type='integer',
                description='Seconds before the command is killed (default 120, max 1800).',
                required=False,
            ),
            ParamSpec(
                name='cwd',
                type='string',
                description='Directory to run in (default: current directory).',
                required=False,
            ),
            ParamSpec(
                name='background',
                type='boolean',
                description='Run in the background (dev servers); output goes to a log file.',
                required=False,
            ),
        ),
    ),
    ToolSpec(
        name='glob_files',
        kind='native',
        permission=Permission('read_only'),
        description='Find files matching a glob pattern. Use this to locate files by name, extension, or directory pattern.\n\nExample: glob_files {"pattern":"**/*.py","max_results":100}\nExample: glob_files {"pattern":"tests/test_*.py"}',
        params=(
            ParamSpec(
                name='pattern',
                type='string',
                description="Glob pattern, e.g. '**/*.py', 'src/**/*.rs', '*.toml'",
                required=True,
            ),
            ParamSpec(
                name='max_results',
                type='integer',
                description='Maximum number of results. Default: 100',
                required=False,
            ),
        ),
    ),
    ToolSpec(
        name='search_code',
        kind='native',
        permission=Permission('read_only'),
        description="Semantic+lexical code search over the indexed workspace. Use for plain-English queries ('where do we encrypt passwords'); for exact strings prefer grep. Params: query (required), k=8, scope='workspace'|'current_dir'.",
        mcp_input_schema={
            'type': 'object',
            'properties': {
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
            'required': ['query'],
            'additionalProperties': False,
        },
    ),
    ToolSpec(
        name='recall_chat',
        kind='native',
        permission=Permission('read_only'),
        description='Semantic recall of earlier messages from the *current* chat. Use when the user references something you no longer have in context. Per-chat only. Returns hits sorted by relevance. Params: query (required), k=5.',
        mcp_input_schema={
            'type': 'object',
            'properties': {
                'query': {
                    'type': 'string',
                    'description': 'What you want to remember (plain English).',
                },
                'k': {
                    'type': 'integer',
                    'description': 'Number of recall hits (default 5, max 20).',
                },
            },
            'required': ['query'],
            'additionalProperties': False,
        },
    ),
    # Plans: visible in every mode that whitelists them (READ_ONLY) so the
    # agent can author plans in plan mode and execute them in agent mode.
    ToolSpec(
        name='create_plan',
        kind='native',
        permission=Permission('read_only'),
        description='Create a plan pinned to the chat banner. Use in plan mode. Limit: 3 active per chat. Returns: id, status, markdown.',
        mcp_input_schema={
            'type': 'object',
            'properties': {
                'title': {
                    'type': 'string',
                    'description': "Plan title, ≤ 60 chars (e.g. 'Add SQLite audit log').",
                },
                'summary': {
                    'type': 'string',
                    'description': (
                        '1–3 short paragraphs explaining context, key tradeoffs, '
                        'and the final shape of the change. NO numbered list here.'
                    ),
                },
                'steps': {
                    'type': 'array',
                    'description': 'Ordered list of {title, detail} objects (≥ 1 step).',
                    'items': _PLAN_STEP_SCHEMA,
                    'minItems': 1,
                },
            },
            'required': ['title', 'summary', 'steps'],
            'additionalProperties': False,
        },
    ),
    ToolSpec(
        name='patch_plan',
        kind='native',
        permission=Permission('read_only'),
        description='Edit a plan (title / summary / steps). Step status preserved by title match. At least one of title|summary|steps must be set.',
        mcp_input_schema={
            'type': 'object',
            'properties': {
                'plan_id': {'type': 'string', 'description': 'Plan id to edit.'},
                'title': {'type': 'string', 'description': 'New plan title.'},
                'summary': {'type': 'string', 'description': 'New plan summary.'},
                'steps': {
                    'type': 'array',
                    'description': 'Replacement step list; preserves status by title match.',
                    'items': _PLAN_STEP_SCHEMA,
                },
            },
            'required': ['plan_id'],
            'additionalProperties': False,
        },
    ),
    ToolSpec(
        name='mark_step',
        kind='native',
        permission=Permission('read_only'),
        description="Update one plan step's status (pending|in_progress|done|skipped). Call before and after each step when executing a plan.",
        mcp_input_schema={
            'type': 'object',
            'properties': {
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
            'required': ['plan_id', 'step_n', 'status'],
            'additionalProperties': False,
        },
    ),
    ToolSpec(
        name='list_plans',
        kind='native',
        permission=Permission('read_only'),
        description='List plans (id/title/status/done count). Use to find a plan_id.',
        mcp_input_schema={
            'type': 'object',
            'properties': {
                'status': {
                    'type': 'string',
                    'enum': ['active', 'draft', 'building', 'completed', 'rejected', 'all'],
                    'description': "Optional status filter (default 'all').",
                },
            },
            'additionalProperties': False,
        },
    ),
    # Inter-session tools (Sessions API v2): see/message the other chats of
    # this project. send_to_session is PROPOSE (never needs confirmation)
    # and therefore hidden in read-only ask mode.
    ToolSpec(
        name='list_sessions',
        kind='native',
        permission=Permission('read_only'),
        description='List the other chat sessions (agents) of this project: chat_id, title, status (idle/running/awaiting_approval/error), mode and a preview of the last message. Params: none.',
    ),
    ToolSpec(
        name='read_session',
        kind='native',
        permission=Permission('read_only'),
        description='Read the last messages (text only) of another session of this project, e.g. to see what it found or decided. Params: chat_id (required, from list_sessions), last_n=6.',
        params=(
            ParamSpec(
                name='chat_id',
                type='string',
                description='Target session id (from list_sessions).',
                required=True,
            ),
            ParamSpec(
                name='last_n',
                type='integer',
                description='How many of the latest messages to return (default 6, max 30).',
                required=False,
            ),
        ),
    ),
    ToolSpec(
        name='send_to_session',
        kind='native',
        permission=Permission('propose'),
        description="Send a message to another session of this project. It lands in that session's inbox and is shown to its agent as a user message at the start of its next run. start=true also starts that run right away when the session is idle and its mode allows no more than yours. Params: chat_id (required), message (required), start=false.",
        params=(
            ParamSpec(
                name='chat_id',
                type='string',
                description='Target session id (from list_sessions).',
                required=True,
            ),
            ParamSpec(
                name='message',
                type='string',
                description='What to tell the other session.',
                required=True,
            ),
            ParamSpec(
                name='start',
                type='boolean',
                description='Start a run in the target now if it is idle (default false).',
                required=False,
            ),
        ),
    ),
    ToolSpec(
        name='lsp_definition',
        kind='native',
        permission=Permission('read_only'),
        description='Jump to the definition of a symbol via LSP. Pass the file and a 1-based position (line, character). Returns up to a few `locations`, each with a 5-line snippet around the definition so you can see the signature without an extra `read_file`.\n\nExample: lsp_definition {"path":"src/codeagents/agent.py","line":135,"character":9}',
        params=(
            ParamSpec(name='path', type='string', description='Workspace-relative file path', required=True),
            ParamSpec(name='line', type='integer', description='1-based line of the symbol', required=True),
            ParamSpec(name='character', type='integer', description='1-based column (default 1)', required=False),
        ),
    ),
    ToolSpec(
        name='lsp_references',
        kind='native',
        permission=Permission('read_only'),
        description='Find all references to a symbol via LSP. Returns up to `limit` references, each with a 1-line snippet. Set `include_declaration=true` to also include the definition site.\n\nExample: lsp_references {"path":"src/codeagents/agent.py","line":135,"character":9,"include_declaration":false,"limit":20}',
        params=(
            ParamSpec(name='path', type='string', description='Workspace-relative file path', required=True),
            ParamSpec(name='line', type='integer', description='1-based line', required=True),
            ParamSpec(name='character', type='integer', description='1-based column (default 1)', required=False),
            ParamSpec(name='include_declaration', type='boolean', description='Include the declaration site (default false)', required=False),
            ParamSpec(name='limit', type='integer', description='Cap on returned references (default 50)', required=False),
        ),
    ),
    ToolSpec(
        name='lsp_hover',
        kind='native',
        permission=Permission('read_only'),
        description='Get type information and docstring for a symbol via LSP hover. Returns a markdown string. Cheap way to check signatures before editing.\n\nExample: lsp_hover {"path":"src/codeagents/agent.py","line":135,"character":9}',
        params=(
            ParamSpec(name='path', type='string', description='Workspace-relative file path', required=True),
            ParamSpec(name='line', type='integer', description='1-based line', required=True),
            ParamSpec(name='character', type='integer', description='1-based column (default 1)', required=False),
        ),
    ),
    ToolSpec(
        name='lsp_workspace_symbol',
        kind='native',
        permission=Permission('read_only'),
        description='Search for symbols across the workspace via LSP `workspace/symbol`. Pass a substring; returns up to `limit` matches with file/line. Use this when you know a name but not where it lives.\n\nExample: lsp_workspace_symbol {"query":"AgentCore","limit":20}',
        params=(
            ParamSpec(name='query', type='string', description='Substring of the symbol name', required=True),
            ParamSpec(name='limit', type='integer', description='Cap on returned symbols (default 50)', required=False),
        ),
    ),
    ToolSpec(
        name='lsp_diagnostics',
        kind='native',
        permission=Permission('read_only'),
        description='Run the LSP server over a file and return current diagnostics (errors/warnings/hints) without modifying it. Useful for a one-off lint check.\n\nExample: lsp_diagnostics {"path":"src/codeagents/agent.py"}',
        params=(
            ParamSpec(name='path', type='string', description='Workspace-relative file path', required=True),
        ),
    ),
    ToolSpec(
        name='code_context',
        kind='native',
        permission=Permission('read_only'),
        description='One-shot context bundle for a code target. Combines LSP precision (definition + references + hover + diagnostics) with semantic neighbors from the embedding index, plus the nearest tests touching the same file. Use this when you want \"everything I need to safely change X\" in a single call.\n\n`target` accepts: `path:line:col` for a point in code, `path` for a whole-file overview, or a bare symbol name (used for `workspace/symbol`).\n\nExample: code_context {"target":"src/codeagents/agent.py:135:9"}\nExample: code_context {"target":"AgentCore"}\nExample: code_context {"target":"src/codeagents/agent.py","include_tests":false,"include_rag":true,"k":3}',
        params=(
            ParamSpec(name='target', type='string', description='`path`, `path:line:col`, or a symbol name', required=True),
            ParamSpec(name='include_rag', type='boolean', description='Include semantic neighbors from the embedding index (default true)', required=False),
            ParamSpec(name='include_tests', type='boolean', description='Include nearest tests touching the same file (default true)', required=False),
            ParamSpec(name='k', type='integer', description='Cap on rag_neighbors / nearest_tests (default 5)', required=False),
        ),
    ),
)

__all__ = ['NATIVE_TOOL_SPECS']
