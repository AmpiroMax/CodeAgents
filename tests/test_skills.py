"""Agent Skills (SKILL.md) discovery, prompt listing, use_skill, AGENTS.md."""

from __future__ import annotations

from pathlib import Path

import pytest

from codeagents.capabilities import capability_prompt_sections
from codeagents.capabilities.project_instructions import (
    MAX_INSTRUCTIONS_CHARS,
    project_instructions_section,
)
from codeagents.capabilities.skills import (
    MAX_BODY_CHARS,
    MAX_SKILLS_IN_PROMPT,
    MAX_SKILLS_SECTION_CHARS,
    discover_skills,
    parse_frontmatter,
    skills_prompt_section,
    use_skill,
)
from codeagents.core.orchestrator import AgentCore
from codeagents.core.schemas import Chat, TextContent, UserMessage
from codeagents.core.workspace import Workspace


@pytest.fixture(autouse=True)
def _isolated_user_skills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Never pick up the developer's real ~/.codeagents/skills."""
    user_dir = tmp_path / "_user_skills"
    monkeypatch.setenv("CODEAGENTS_USER_SKILLS_DIR", str(user_dir))
    return user_dir


def _skill(base: Path, dirname: str, frontmatter: str, body: str = "Do the thing.\n") -> Path:
    folder = base / dirname
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(f"---\n{frontmatter}\n---\n{body}", encoding="utf-8")
    return folder


# ── Frontmatter ─────────────────────────────────────────────────────────


def test_frontmatter_scalars_quotes_and_nested_maps() -> None:
    meta, body = parse_frontmatter(
        "---\n"
        "name: my-skill\n"
        'description: "Use when: building \\"games\\""\n'
        "license: 'Apache 2.0' # trailing comment\n"
        "allowed-tools: [read_file, bash]\n"
        "metadata:\n"
        "  author: someone\n"
        "  version: '1.2'\n"
        "---\n"
        "# Title\n\nBody text.\n"
    )
    assert meta["name"] == "my-skill"
    assert meta["description"] == 'Use when: building "games"'
    assert meta["license"] == "Apache 2.0"
    assert meta["allowed-tools"] == ["read_file", "bash"]
    assert meta["metadata"] == {"author": "someone", "version": "1.2"}
    assert body == "# Title\n\nBody text.\n"


def test_frontmatter_block_and_folded_scalars() -> None:
    meta, _ = parse_frontmatter(
        "---\n"
        "description: >-\n"
        "  Folded line one\n"
        "  and line two.\n"
        "notes: |\n"
        "  keep\n"
        "  lines\n"
        "plain: starts here\n"
        "  and continues # not a comment start\n"
        "---\n"
    )
    assert meta["description"] == "Folded line one and line two."
    assert meta["notes"] == "keep\nlines"
    assert meta["plain"].startswith("starts here and continues")


def test_no_frontmatter_returns_whole_text_as_body() -> None:
    meta, body = parse_frontmatter("# Just markdown\n")
    assert meta == {} and body == "# Just markdown\n"
    # Unterminated frontmatter is not frontmatter.
    meta, body = parse_frontmatter("---\nname: x\n")
    assert meta == {}


# ── Discovery ───────────────────────────────────────────────────────────


def test_builtin_skills_are_discovered(tmp_path: Path) -> None:
    names = {s.name: s for s in discover_skills(tmp_path)}
    assert {s.name for s in names.values() if s.source == "builtin"} == {
        "browser-game", "desktop-game", "paper-review", "python-project",
    }
    for builtin in ("browser-game", "desktop-game", "paper-review", "python-project"):
        assert builtin in names
        assert names[builtin].source == "builtin"
        assert names[builtin].description
        # Built-ins follow the spec: frontmatter name == folder name.
        assert names[builtin].dir.name == builtin


def test_precedence_project_over_claude_over_user_over_builtin(
    tmp_path: Path, _isolated_user_skills: Path
) -> None:
    ws = tmp_path / "ws"
    _skill(ws / ".codeagents" / "skills", "browser-game", "name: browser-game\ndescription: PROJECT")
    _skill(ws / ".claude" / "skills", "browser-game", "name: browser-game\ndescription: CLAUDE")
    _skill(ws / ".claude" / "skills", "deploy", "name: deploy\ndescription: CLAUDE deploy")
    _skill(_isolated_user_skills, "deploy", "name: deploy\ndescription: USER deploy")
    _skill(_isolated_user_skills, "notes", "name: notes\ndescription: USER notes")
    _skill(_isolated_user_skills, "paper-review", "name: paper-review\ndescription: USER papers")

    skills = {s.name: s for s in discover_skills(ws)}
    assert (skills["browser-game"].description, skills["browser-game"].source) == (
        "PROJECT",
        "project",
    )
    assert (skills["deploy"].description, skills["deploy"].source) == ("CLAUDE deploy", "claude")
    assert skills["notes"].source == "user"
    assert skills["paper-review"].description == "USER papers"
    assert skills["python-project"].source == "builtin"


def test_name_and_description_fallbacks(tmp_path: Path) -> None:
    base = tmp_path / ".codeagents" / "skills"
    # No name: folder name. No description: first body paragraph.
    _skill(base, "lint-fix", "license: MIT", body="# Lint\n\nRun the linter\nand fix.\n\nMore.\n")
    # Invalid name characters fall back to the folder name too.
    _skill(base, "safe-name", "name: bad name!\ndescription: ok")
    # Neither description nor body: not a usable skill.
    _skill(base, "empty", "name: empty", body="")
    (base / "no-skill-file").mkdir()

    skills = {s.name: s for s in discover_skills(tmp_path)}
    assert skills["lint-fix"].description == "Run the linter and fix."
    assert "safe-name" in skills
    assert "empty" not in skills and "no-skill-file" not in skills


# ── Prompt section ──────────────────────────────────────────────────────


def test_prompt_section_is_sorted_and_stable(tmp_path: Path) -> None:
    base = tmp_path / ".codeagents" / "skills"
    for name in ("zeta", "alpha", "mid"):  # created out of order
        _skill(base, name, f"name: {name}\ndescription: {name} skill")
    first = skills_prompt_section(discover_skills(tmp_path))
    second = skills_prompt_section(discover_skills(tmp_path))
    assert first == second
    assert first.startswith("## Skills\n")
    lines = [line for line in first.splitlines() if line.startswith("- ")]
    listed = [line[2:].split(" — ")[0] for line in lines]
    assert listed == sorted(listed, key=str.lower)
    assert "- alpha — alpha skill" in first


def test_prompt_section_is_capped(tmp_path: Path) -> None:
    base = tmp_path / ".codeagents" / "skills"
    for i in range(45):
        _skill(base, f"skill-{i:02d}", f"name: skill-{i:02d}\ndescription: {'word ' * 80}")
    section = skills_prompt_section(discover_skills(tmp_path))
    entries = [line for line in section.splitlines() if line.startswith("- skill-")]
    assert len(entries) <= MAX_SKILLS_IN_PROMPT
    assert sum(len(e) + 1 for e in entries) <= MAX_SKILLS_SECTION_CHARS
    assert all(len(e) < 200 for e in entries)  # descriptions are clipped
    assert "more skills with use_skill and a query" in section
    assert len(section) < MAX_SKILLS_SECTION_CHARS + 600


def test_system_prompt_lists_skills_before_environment(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)
    chat = Chat(messages=[UserMessage(index=0, content=[TextContent(text="hi")])])
    first = agent._ensure_system_prompt(chat, mode="agent", model_name="qwen3.6:27b")
    second = agent._ensure_system_prompt(chat, mode="agent", model_name="qwen3.6:27b")
    text = first.messages[0].text()
    assert text == second.messages[0].text()  # cacheable prefix
    assert "## Skills" in text and "- browser-game — " in text
    assert text.index("## Skills") < text.index("## Environment")
    # The agent prompt tells the model when to use the new tools.
    assert "call use_skill" in text and "Discover task" in text


def test_every_mode_can_load_skills_but_only_agent_delegates(tmp_path: Path) -> None:
    from codeagents.core.orchestrator import AgentCore

    agent = AgentCore.from_workspace(tmp_path)
    for mode in ("agent", "plan", "ask"):
        names = {tool.name for tool in agent._agent_tools_as_specs(mode=mode)}
        assert "use_skill" in names
        assert ("task" in names) == (mode == "agent")


# ── use_skill ───────────────────────────────────────────────────────────


def test_use_skill_returns_body_and_files(tmp_path: Path) -> None:
    folder = _skill(
        tmp_path / ".codeagents" / "skills",
        "release",
        "name: release\ndescription: Cut a release",
        body="# Release\n\nRun scripts/check.sh first.\n",
    )
    (folder / "scripts").mkdir()
    (folder / "scripts" / "check.sh").write_text("echo ok\n", encoding="utf-8")
    (folder / "reference.md").write_text("ref\n", encoding="utf-8")

    out = use_skill(tmp_path, {"name": "release"})
    assert out["name"] == "release" and out["source"] == "project"
    assert out["instructions"].startswith("# Release")
    assert out["files"] == ["reference.md", "scripts/check.sh"]
    assert out["dir"] == str(folder.resolve())
    assert "truncated" not in out

    # Case-insensitive lookup; reading a supporting file.
    ref = use_skill(tmp_path, {"name": "RELEASE", "file": "scripts/check.sh"})
    assert ref["content"] == "echo ok\n"
    # Nothing outside the skill folder.
    escape = use_skill(tmp_path, {"name": "release", "file": "../../../etc/passwd"})
    assert "error" in escape


def test_use_skill_truncates_and_reports_unknown(tmp_path: Path) -> None:
    _skill(
        tmp_path / ".codeagents" / "skills",
        "huge",
        "name: huge\ndescription: big",
        body="x" * (MAX_BODY_CHARS * 2),
    )
    out = use_skill(tmp_path, {"name": "huge"})
    assert out["truncated"] is True
    assert len(out["instructions"]) < MAX_BODY_CHARS + 300

    missing = use_skill(tmp_path, {"name": "nope"})
    assert "error" in missing and "browser-game" in missing["available"]


def test_use_skill_is_registered_with_schema(tmp_path: Path) -> None:
    agent = AgentCore.from_workspace(tmp_path)
    spec = agent.tools.get("use_skill")
    assert {p.name for p in spec.params} == {"name", "file", "query"}
    # Declared params are accepted by the dispatcher (not "extra args").
    result = agent.call_tool("use_skill", {"name": "python-project"}).result
    assert "venv" in result["instructions"]


def test_use_skill_searches_hidden_user_skills(tmp_path: Path, _isolated_user_skills: Path) -> None:
    for i in range(MAX_SKILLS_IN_PROMPT + 1):
        name = f"aa-{i:02d}"
        _skill(_isolated_user_skills, name, f"name: {name}\ndescription: Other workflow")
    _skill(_isolated_user_skills, "zz-release", "name: zz-release\ndescription: Release ledger")
    assert "zz-release" not in skills_prompt_section(discover_skills(tmp_path))
    agent = AgentCore.from_workspace(tmp_path)
    try:
        result = agent.call_tool("use_skill", {"query": "LEDGER"}).result
        assert result == {"matches": [{"name": "zz-release", "description": "Release ledger"}], "total": 1}
        assert agent.call_tool("use_skill", {"name": "zz-release"}).result["source"] == "user"
        assert "error" in agent.call_tool("use_skill", {"query": " ", "name": "zz-release"}).result
    finally:
        agent.shutdown()


# ── AGENTS.md ───────────────────────────────────────────────────────────


def test_agents_md_is_included_in_system_prompt(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("Run tests with `make test`.\n", encoding="utf-8")
    (tmp_path / "CLAUDE.md").write_text("CLAUDE-ONLY\n", encoding="utf-8")
    agent = AgentCore.from_workspace(tmp_path)
    chat = Chat(messages=[UserMessage(index=0, content=[TextContent(text="hi")])])
    text = agent._ensure_system_prompt(chat, mode="agent").messages[0].text()
    assert "## Project instructions" in text
    assert "Run tests with `make test`." in text
    assert "CLAUDE-ONLY" not in text  # AGENTS.md wins over CLAUDE.md
    assert text.index("## Project instructions") < text.index("## Environment")


def test_claude_md_fallback_truncation_and_absence(tmp_path: Path) -> None:
    assert project_instructions_section(tmp_path, tmp_path) == ""
    (tmp_path / "CLAUDE.md").write_text("y" * (MAX_INSTRUCTIONS_CHARS * 3), encoding="utf-8")
    section = project_instructions_section(tmp_path, tmp_path)
    assert section.startswith("## Project instructions")
    assert "truncated; read_file CLAUDE.md" in section
    assert len(section) < MAX_INSTRUCTIONS_CHARS + 300


def test_cwd_subproject_instructions_are_added(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("ROOT RULES\n", encoding="utf-8")
    sub = tmp_path / "game"
    sub.mkdir()
    (sub / "AGENTS.md").write_text("GAME RULES\n", encoding="utf-8")
    section = project_instructions_section(tmp_path, sub)
    assert section.index("ROOT RULES") < section.index("GAME RULES")
    assert "From game/AGENTS.md" in section
    # A cwd outside the workspace is not this project's.
    outside = tmp_path.parent / f"{tmp_path.name}-other"
    outside.mkdir()
    (outside / "AGENTS.md").write_text("FOREIGN\n", encoding="utf-8")
    assert "FOREIGN" not in project_instructions_section(tmp_path, outside)


def test_capability_sections_empty_without_skills_or_agents_md(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codeagents.capabilities import skills as skills_mod

    monkeypatch.setattr(skills_mod, "BUILTIN_SKILLS_DIR", tmp_path / "none")
    assert capability_prompt_sections(Workspace.from_path(tmp_path)) == ""


def test_browser_game_skill_puts_a_playable_game_first(tmp_path: Path) -> None:
    """Nightly 2026-10-12/13: qwen3.8 spent whole 45-min runs on a maze
    generator script and on node tests while no playable index.html existed."""
    skill = {s.name: s for s in discover_skills(tmp_path)}["browser-game"]
    text = (skill.dir / "SKILL.md").read_text(encoding="utf-8")
    order = text.index("## Order of work")
    assert order < text.index("## Files") and "playable version first" in text
    assert "No helper scripts or generators" in text and "typed\n  by hand" in text
