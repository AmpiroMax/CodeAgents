"""Capability layer: what the agent can load on demand.

Small local models (27B-class, 32k context) cannot afford dozens of tool
schemas and raw tool output in every request. This package follows the
progressive-disclosure plan of docs/architecture-v2-proposal.md §2:

* :mod:`.skills` — Agent Skills (``SKILL.md``): names + descriptions in the
  prompt, bodies loaded by the ``use_skill`` tool;
* :mod:`.project_instructions` — ``AGENTS.md`` / ``CLAUDE.md`` in the prompt;
* :mod:`.subagents` — the ``task`` tool: exploration in an isolated context.
"""

from __future__ import annotations

from typing import Any

from codeagents.capabilities.project_instructions import project_instructions_section
from codeagents.capabilities.skills import discover_skills, skills_prompt_section


def capability_prompt_sections(workspace: Any, *, include_skills: bool = True) -> str:
    """``## Skills`` + ``## Project instructions`` for the system prompt.

    Returns "" or the sections followed by a blank line. Both only change
    when files on disk change, so they sit in the cacheable prefix.
    """
    sections: list[str] = []
    try:
        skills = skills_prompt_section(discover_skills(workspace.root)) if include_skills else ""
    except Exception:
        skills = ""
    if skills:
        sections.append(skills)
    try:
        project = project_instructions_section(workspace.root, workspace.cwd)
    except Exception:
        project = ""
    if project:
        sections.append(project)
    return "\n\n".join(sections) + "\n\n" if sections else ""


__all__ = ["capability_prompt_sections"]
