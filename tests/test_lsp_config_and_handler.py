"""Config loader tests for the LSP layer.

The legacy single-shot ``lsp_query`` tool was removed in the honest
refactor; only the config parser is left to test here. Manager and tool
behaviour are covered by ``test_lsp_manager.py`` and ``test_lsp_tools.py``.
"""

from __future__ import annotations

from pathlib import Path

import codeagents.lsp.config as lsp_config
from codeagents.lsp.config import filter_enabled, load_lsp_servers, load_lsp_servers_for_project
from codeagents.lsp.session import _suffix_lang

_ROOT = Path(__file__).resolve().parents[1]


def test_load_lsp_servers_missing_file(tmp_path: Path) -> None:
    assert load_lsp_servers(tmp_path / "nope.toml") == []


def test_load_lsp_servers_parses_rows(tmp_path: Path) -> None:
    p = tmp_path / "lsp.toml"
    p.write_text(
        """
[servers.a]
enabled = true
command = "rust-analyzer"
args = []

[servers.b]
enabled = false
command = "pylsp"
args = ["-v"]
""",
        encoding="utf-8",
    )
    rows = load_lsp_servers(p)
    assert len(rows) == 2
    assert rows[0].name == "a"
    assert rows[0].enabled is True
    assert rows[1].enabled is False


def test_load_lsp_servers_for_project_merges(tmp_path: Path) -> None:
    """``registry/lsp.toml`` overrides ``config/lsp.toml`` by entry name."""
    (tmp_path / "config").mkdir()
    (tmp_path / "registry").mkdir()
    (tmp_path / "config" / "lsp.toml").write_text(
        '[servers.shared]\nenabled = false\ncommand = "old"\nargs = []\n',
        encoding="utf-8",
    )
    (tmp_path / "registry" / "lsp.toml").write_text(
        '[servers.shared]\nenabled = true\ncommand = "new"\nargs = ["--stdio"]\n',
        encoding="utf-8",
    )
    rows = load_lsp_servers_for_project(tmp_path)
    by_name = {r.name: r for r in rows}
    assert by_name["shared"].command == "new"
    assert by_name["shared"].enabled is True


_AUTO_TOML = """
[servers.auto_one]
enabled = "auto"
command = "fake-langserver"
args = ["--stdio"]
languages = ["python"]

[servers.on]
enabled = true
command = "missing-langserver"
args = []

[servers.off]
enabled = false
command = "fake-langserver"
args = []
"""


def _load_auto(tmp_path: Path, monkeypatch, *, env: str, on_path: set[str]) -> dict:
    """Parse ``_AUTO_TOML`` with ``CODEAGENTS_LSP_AUTO=env`` and a fake PATH."""
    monkeypatch.setenv("CODEAGENTS_LSP_AUTO", env)
    monkeypatch.setattr(
        lsp_config.shutil, "which", lambda cmd, *a, **kw: f"/bin/{cmd}" if cmd in on_path else None
    )
    p = tmp_path / "lsp.toml"
    p.write_text(_AUTO_TOML, encoding="utf-8")
    return {r.name: r for r in load_lsp_servers(p)}


def test_auto_enabled_when_command_on_path(tmp_path: Path, monkeypatch) -> None:
    rows = _load_auto(tmp_path, monkeypatch, env="1", on_path={"fake-langserver"})
    assert rows["auto_one"].enabled is True
    assert rows["auto_one"].auto is True
    # Explicit values are untouched by auto resolution.
    assert rows["on"].enabled is True and rows["on"].auto is False
    assert rows["off"].enabled is False and rows["off"].auto is False
    assert [e.name for e in filter_enabled(rows.values())] == ["auto_one", "on"]


def test_auto_disabled_when_command_missing(tmp_path: Path, monkeypatch) -> None:
    rows = _load_auto(tmp_path, monkeypatch, env="1", on_path=set())
    assert rows["auto_one"].enabled is False
    assert rows["auto_one"].auto is True
    # ``enabled = true`` stays on even off PATH; the manager skips it at start.
    assert rows["on"].enabled is True


def test_auto_switched_off_by_env(tmp_path: Path, monkeypatch) -> None:
    rows = _load_auto(tmp_path, monkeypatch, env="0", on_path={"fake-langserver"})
    assert rows["auto_one"].enabled is False
    assert rows["on"].enabled is True
    assert rows["off"].enabled is False


def test_registry_lsp_toml_uses_auto_and_has_gopls(monkeypatch) -> None:
    monkeypatch.setenv("CODEAGENTS_LSP_AUTO", "1")
    monkeypatch.setattr(
        lsp_config.shutil, "which", lambda cmd, *a, **kw: "/bin/gopls" if cmd == "gopls" else None
    )
    rows = {r.name: r for r in load_lsp_servers(_ROOT / "registry" / "lsp.toml")}
    names = ("pyright", "rust_analyzer", "tsserver", "gopls")
    assert set(names) <= set(rows)
    assert all(rows[n].auto for n in names)
    gopls = rows["gopls"]
    assert (gopls.command, gopls.args) == ("gopls", [])
    assert gopls.languages == ("go",)
    assert gopls.root_markers == ("go.mod",)
    assert gopls.enabled is True
    assert rows["pyright"].enabled is False
    assert _suffix_lang(".go") == "go"


def test_legacy_config_placeholder_stays_disabled(monkeypatch) -> None:
    monkeypatch.setenv("CODEAGENTS_LSP_AUTO", "1")
    rows = load_lsp_servers(_ROOT / "config" / "lsp.toml")
    assert rows and all(r.enabled is False and r.auto is False for r in rows)


def test_agent_hides_lsp_tools_when_no_server_is_enabled(tmp_path: Path, monkeypatch) -> None:
    from codeagents.core.orchestrator import AgentCore
    from codeagents.lsp.config import LspServerEntry

    # Auto entries are off in the suite (CODEAGENTS_LSP_AUTO=0): no manager,
    # so the LSP tools are not advertised just to fail.
    agent = AgentCore.from_workspace(tmp_path)
    assert agent.lsp is None
    names = {s.name for s in agent._agent_tools_as_specs(mode="agent")}
    assert "lsp_definition" not in names and "read_file" in names
    agent.shutdown()

    enabled = LspServerEntry(
        name="fake", enabled=True, command="fake-langserver", args=[], languages=("python",)
    )
    monkeypatch.setattr("codeagents.lsp.load_lsp_servers_for_project", lambda _root: [enabled])
    manager = AgentCore._build_lsp_manager(agent.workspace)
    assert manager is not None  # started lazily: nothing is spawned yet
    manager.shutdown_all()
