"""Recover an explicitly labelled checklist from the visible final answer."""

from __future__ import annotations

import re

from codeagents.core.schemas import AssistantMessage, TextContent
from codeagents.stores.plan import MAX_PLAN_STEPS, Plan, PlanStore

_HEADING = re.compile(
    r"(?:working steps|checklist|plan|implementation plan|action plan|рабочие шаги|чек[- ]?лист"
    r"|план(?: (?:реализации|работы|действий))?)(?: \(по шагам\))?", re.IGNORECASE,
)
_ITEM = re.compile(r"([1-9]\d*)[.)]\s+(.+)")


def save_written_plan(message: AssistantMessage, store: PlanStore, *, chat_id: str, workspace: str) -> Plan | None:
    text = "\n".join(block.text for block in message.content if isinstance(block, TextContent))
    title = ""
    steps: list[dict[str, str]] = []
    fence = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            if title:
                break
            marker = stripped[:3]
            if not fence or fence == marker:
                fence = "" if fence else marker
            continue
        if fence:
            continue
        if not title:
            heading = stripped.lstrip("#").strip().strip("*: ").strip()
            if _HEADING.fullmatch(heading):
                title = heading
            continue
        if not stripped:
            continue
        item = _ITEM.fullmatch(stripped)
        if item and len(line) - len(line.lstrip()) <= 3:
            if int(item[1]) != len(steps) + 1 or len(steps) == MAX_PLAN_STEPS:
                return None
            value = item[2].strip()
            label = re.fullmatch(r"\*\*(.+?)\*\*\s*[:—–-]?\s*(.*)", value)
            steps.append({"title": label[1].rstrip(":") if label else value, "detail": label[2] if label else ""})
        elif steps and line.startswith(("  ", "\t")):
            steps[-1]["detail"] = (steps[-1]["detail"] + "\n" + stripped).strip()
        elif steps:
            break
        else:
            title = ""
    if len(steps) < 2:
        return None
    return store.create(title=title, summary="", steps=steps, workspace=workspace, chat_id=chat_id,
                        source_message=message.index, kind="checklist")
