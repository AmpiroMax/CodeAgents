# Skills, AGENTS.md and sub-agents

The capability layer gives the agent more on demand without growing the
fixed part of every request (system prompt + tool array, which is also the
cached prompt prefix). It is built for small local models with a 32k window.
Background: `docs/architecture-v2-proposal.md`, section 2. Code:
`src/codeagents/capabilities/`, tools in `src/codeagents/tools/capabilities.py`.

| What | Always in the prompt | Loaded on demand |
|---|---|---|
| Skills | `## Skills`: one `name — description` line per skill (~140 tokens for the 3 built-ins) | `use_skill` returns the body (≤ 8k chars) and the list of other files |
| AGENTS.md | `## Project instructions` (≤ 4k chars, ~1k tokens at the cap) | — |
| Sub-agents | the `task` tool schema (~275 tokens) | a whole separate context per call; only its answer (≤ 2k chars) comes back |

## Skills

A skill is a folder with a `SKILL.md` in the [Agent Skills](https://agentskills.io)
format (the same one Claude Code uses):

```markdown
---
name: release-notes
description: Write release notes from git history — use when asked for a changelog or release notes.
---
# Release notes

1. `git log --oneline <last-tag>..HEAD` …
2. Group by feat / fix / chore …
Run `scripts/collect.sh` to …
```

- `name`: lowercase letters, digits and hyphens, the same as the folder name
  (if it is missing the folder name is used).
- `description`: one sentence saying **what it does and when to use it**: the model
  only sees this line until it loads the skill. Up to 160 characters are shown.
  If it is missing, the first paragraph of the body is used.
- Body: short, practical steps and commands, ideally under ~100 lines. A model with
  a 32k window pays for every line it loads.
- Extra files (scripts, templates, references) can sit next to `SKILL.md`. `use_skill`
  lists them; the model reads them with `use_skill {"name": …, "file": "…"}` or
  `read_file <dir>/<file>`, and runs scripts with `bash`.
- Frontmatter is parsed by a small built-in parser (no PyYAML): `key: value`,
  quoted strings, `|` / `>` blocks and one level of nested maps or lists.
  Other fields (`license`, `metadata`, `allowed-tools`) are read but ignored.

### Where skills live

Searched in this order. The first skill with a given name wins, so a project can
override a user or built-in skill:

1. `<workspace>/.codeagents/skills/<name>/SKILL.md`
2. `<workspace>/.claude/skills/<name>/SKILL.md` (Claude Code project skills work as-is)
3. `~/.codeagents/skills/<name>/SKILL.md` (override the folder with `CODEAGENTS_USER_SKILLS_DIR`)
4. `registry/skills/<name>/SKILL.md`: built-in `browser-game`, `paper-review` and `python-project`

The listing is sorted by name and capped at 30 skills / 1.5k characters; any
remaining skills are named in one overflow line. It changes only when skill
files change, so it stays in the cacheable prefix. `use_skill` is available in
every mode (agent, plan, ask, research).

Project skills and AGENTS.md come from the repository you open and go into
the prompt as written. Treat them like code from that repository, and don't
open untrusted repositories with an agent that can run commands.

## AGENTS.md

If the workspace root has an `AGENTS.md` (or a `CLAUDE.md` when there is no
AGENTS.md), it is added to the system prompt under `## Project instructions`.
If the current directory is a sub-project inside the workspace with its own
file, that file is added after the root one. Both share a 4,000-character cap,
and the rest is replaced by a pointer to `read_file`. Put build/test commands,
the layout and the conventions there, not whole manuals.

## Sub-agents: the `task` tool

```
task {"description": "find config loading",
      "prompt": "Where is the config file parsed and which keys are read? Answer with paths:lines.",
      "mode": "explore"}
```

- The sub-agent runs on the chat's model with a **fresh message list**: an explorer
  system prompt (rules, AGENTS.md, environment) and the `prompt`. It never sees
  the parent conversation, so the prompt must be self-contained.
- Toolbox (`explore`): `read_file`, `ls`, `grep`, `glob_files`, `web_search`,
  `web_fetch`, `paper_search`, `read_pdf`. It is read-only and cannot call `task`,
  so there is no recursion. The budget is 25 tool calls. When it runs out, the model
  is asked to answer with what it has, and stray calls get an error instead of running.
- The parent gets only `{"status", "answer", "tool_calls", …}`. The answer is capped
  at 2,000 characters. The child's tool output never enters the parent's context.
  Child tool results are capped at 6k characters, and stale ones are cut down to stubs
  when the child's context fills up.
- The sub-agent runs synchronously inside the parent's tool call, one model at a
  time. Its progress streams to clients as `notice` events (`[task] read_file src/x.py`);
  the event contract is unchanged. The orchestrator drives it
  (`AgentCore.complete_chat_stream` → `capabilities.subagents.run_task`). A direct
  `call_tool("task")` from the CLI or HTTP returns an error because there is no
  chat model to run it on.
- Available only in `agent` mode. `SUBAGENT_MODES` in `capabilities/subagents.py` is
  where a `review` mode (read-only diff review) would go.
- Cost: with one Ollama slot (`OLLAMA_NUM_PARALLEL=1`), the child's requests evict the
  parent's KV cache, so the parent re-reads its prompt once after the task. That is
  cheap next to a dozen raw tool results staying in the parent's context for the
  rest of the chat.
