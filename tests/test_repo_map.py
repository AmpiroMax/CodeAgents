"""Tests for the Aider-style ``repo_map`` tool."""

from __future__ import annotations

import json
import os
import re
import textwrap
from pathlib import Path

import pytest

from codeagents.core.modes import whitelist_for
from codeagents.core.permissions import Permission
from codeagents.core.workspace import Workspace
from codeagents.tools import build_native_registry
from codeagents.tools import repo_map as rm


@pytest.fixture(autouse=True)
def _fresh_cache():
    rm.clear_cache()
    yield
    rm.clear_cache()


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return path


def _outline(text: str, lang: str) -> list[tuple[int, str]]:
    defs, _refs = rm._parse_file(textwrap.dedent(text), lang)
    return [(d.depth, d.signature) for d in defs]


def _file_order(map_text: str) -> list[str]:
    """File headers of a rendered map, in order (skips the summary line)."""
    return [
        line[:-1]
        for line in map_text.splitlines()[1:]
        if not line.startswith("│") and line.endswith(":")
    ]


# ── Definition extraction ────────────────────────────────────────────


def test_python_signatures() -> None:
    src = '''
    import os

    class Base:
        pass

    class Foo(Base, metaclass=Meta):
        """Doc."""

        def method(self, x: int, *args, key: str = "a", **kwargs) -> str:
            def inner():
                pass
            return ""

        async def fetch(self, /, url, *, timeout: float = 1.0) -> bytes:
            ...

    def helper(path: Path) -> None:
        pass

    if TYPE_CHECKING:
        def typed_only() -> int: ...
    '''
    assert _outline(src, "python") == [
        (0, "class Base:"),
        (0, "class Foo(Base, metaclass=Meta):"),
        (1, "def method(self, x: int, *args, key: str = 'a', **kwargs) -> str"),
        (1, "async def fetch(self, /, url, *, timeout: float = 1.0) -> bytes"),
        (0, "def helper(path: Path) -> None"),
        (0, "def typed_only() -> int"),
    ]


def test_python_long_signature_is_one_truncated_line() -> None:
    params = ", ".join(f"argument_number_{i}: int = {i}" for i in range(20))
    outline = _outline(f"def wide({params}) -> None:\n    pass\n", "python")
    ((depth, sig),) = outline
    assert depth == 0 and "\n" not in sig
    assert len(sig) <= rm._SIG_MAX_CHARS and sig.endswith("...")


def test_typescript_regex_extraction() -> None:
    src = '''
    import { x } from "./x";

    export interface Props {
      name: string;
    }

    export type Mode = "a" | "b";

    export enum Color { Red, Green }

    export function render(props: Props): string {
      return "{";
    }

    export const useThing = async (
      id: string,
      opts?: { deep: boolean },
    ): Promise<void> => {
      const inner = () => 1;
    };

    const notAFunction = (1 + 2) * 3;

    export default class Widget extends Base {
      private secret = 1;
      constructor(private readonly id: string) {
        super();
      }
      async load(url: string): Promise<void> {
        if (url) {
          this.go();
        }
      }
      private hidden(): void {}
      onClick = (e: Event) => {
        return;
      };
    }

    function trailing(): number { return 1; }
    '''
    outline = _outline(src, "ts")
    sigs = [sig for _depth, sig in outline]
    assert (0, "export interface Props") in outline
    assert (0, 'export type Mode = "a" | "b"') in outline
    assert (0, "export enum Color") in outline
    assert (0, "export function render(props: Props): string") in outline
    use_thing = next(s for s in sigs if "useThing" in s)
    assert use_thing.startswith("export const useThing = async (")
    assert use_thing.endswith("): Promise<void>")
    assert (0, "export default class Widget extends Base") in outline
    assert (1, "constructor(private readonly id: string)") in outline
    assert (1, "async load(url: string): Promise<void>") in outline
    assert (1, "onClick = (e: Event)") in outline
    # Top-level tracking recovers after the class body closes.
    assert (0, "function trailing(): number") in outline
    for absent in ("notAFunction", "inner", "hidden", "secret", "if ("):
        assert not any(absent in s for s in sigs), absent


def test_rust_regex_extraction() -> None:
    src = '''
    use std::fmt;

    pub struct Point { pub x: i32, pub y: i32 }

    pub enum Shape {
        Circle(f64),
        Square(f64),
    }

    pub trait Area {
        fn area(&self) -> f64;
    }

    impl Area for Shape {
        fn area(&self) -> f64 {
            match self {
                Shape::Circle(r) => 3.14 * r * r,
                Shape::Square(s) => s * s,
            }
        }
    }

    impl<'a> Point {
        pub fn new(x: i32, y: i32) -> Self {
            Point { x, y }
        }
    }

    pub(crate) async fn fetch<T: Into<String>>(url: T) -> Result<String, Error>
    where
        T: Clone,
    {
        let s = "{";
        Ok(s.into())
    }

    mod tests {
        fn helper() {}
    }
    '''
    assert _outline(src, "rust") == [
        (0, "pub struct Point"),
        (0, "pub enum Shape"),
        (0, "pub trait Area"),
        (1, "fn area(&self) -> f64"),
        (0, "impl Area for Shape"),
        (1, "fn area(&self) -> f64"),
        (0, "impl<'a> Point"),
        (1, "pub fn new(x: i32, y: i32) -> Self"),
        (0, "pub(crate) async fn fetch<T: Into<String>>(url: T) -> Result<String, Error>"),
        (0, "mod tests"),
        (1, "fn helper()"),
    ]


def test_go_regex_extraction() -> None:
    src = '''
    package main

    import "fmt"

    type Server struct {
    \taddr string
    }

    type Handler interface {
    \tServe(req string) error
    }

    func NewServer(addr string) *Server {
    \treturn &Server{addr: addr}
    }

    func (s *Server) Start(port int) (bool, error) {
    \tfmt.Println("{")
    \treturn true, nil
    }
    '''
    assert _outline(src, "go") == [
        (0, "type Server struct"),
        (0, "type Handler interface"),
        (0, "func NewServer(addr string) *Server"),
        (0, "func (s *Server) Start(port int) (bool, error)"),
    ]


def test_references_skip_comments_strings_and_stopwords() -> None:
    _defs, refs = rm._parse_file(
        'const value = buildWidget(); // callsInComment()\nlet s = "inString";\nself.get();\n',
        "ts",
    )
    assert refs.get("buildWidget") == 1
    assert "callsInComment" not in refs and "inString" not in refs
    assert "self" not in refs and "get" not in refs


# ── Ranking ──────────────────────────────────────────────────────────


def _ranking_repo(root: Path) -> None:
    _write(
        root,
        "pkg/core.py",
        """
        class CoreEngine:
            def process_items(self, items: list[str]) -> int:
                return len(items)
        """,
    )
    for name in ("alpha", "beta", "gamma", "delta"):
        _write(
            root,
            f"pkg/{name}.py",
            f"""
            from pkg.core import CoreEngine

            def {name}_runner() -> int:
                engine = CoreEngine()
                return CoreEngine().process_items([]) + engine.process_items([])
            """,
        )
    _write(root, "pkg/lonely.py", "def lonely_function() -> None:\n    pass\n")


def test_most_referenced_file_ranks_first(tmp_path: Path) -> None:
    _ranking_repo(tmp_path)
    out = rm.build_repo_map(tmp_path, tmp_path)
    order = _file_order(out["map"])
    assert order[0] == "pkg/core.py"
    assert order[-1] == "pkg/lonely.py"
    assert out["files"] == out["total_files"] == 6
    assert out["truncated"] is False
    assert "│class CoreEngine:\n│    def process_items(self, items: list[str]) -> int" in out["map"]


def test_focus_file_and_identifier_rank_higher(tmp_path: Path) -> None:
    _ranking_repo(tmp_path)
    by_file = rm.build_repo_map(tmp_path, tmp_path, focus=["pkg/lonely.py"])
    assert _file_order(by_file["map"])[0] == "pkg/lonely.py"
    by_ident = rm.build_repo_map(tmp_path, tmp_path, focus=["lonely_function"])
    assert _file_order(by_ident["map"])[0] == "pkg/lonely.py"
    by_stem = rm.build_repo_map(tmp_path, tmp_path, focus=["lonely"])
    assert _file_order(by_stem["map"])[0] == "pkg/lonely.py"


def test_test_files_rank_after_the_code_they_use(tmp_path: Path) -> None:
    _ranking_repo(tmp_path)
    _write(
        tmp_path,
        "tests/helpers_for_tests.py",
        "def make_fixture_engine() -> None:\n    pass\n",
    )
    for i in range(6):
        _write(
            tmp_path,
            f"tests/test_case_{i}.py",
            "from tests.helpers_for_tests import make_fixture_engine\n"
            "make_fixture_engine()\nmake_fixture_engine()\n",
        )
    order = _file_order(rm.build_repo_map(tmp_path, tmp_path)["map"])
    assert order.index("pkg/core.py") < order.index("tests/helpers_for_tests.py")


def test_token_budget_is_respected(tmp_path: Path) -> None:
    for i in range(60):
        _write(
            tmp_path,
            f"mod_{i:02d}.py",
            f"""
            class Component{i}:
                def configure_component_{i}(self, first_setting: str, second_setting: int = 3) -> dict[str, int]:
                    return {{}}

            def helper_function_{i}(argument_with_long_name: list[str]) -> None:
                pass
            """,
        )
    small = rm.build_repo_map(tmp_path, tmp_path, max_tokens=256)
    assert small["tokens"] <= 256
    assert rm.estimate_tokens(small["map"]) <= 256
    assert small["truncated"] is True
    assert 0 < small["files"] < small["total_files"] == 60
    assert "more files" in small["map"].splitlines()[-1]
    big = rm.build_repo_map(tmp_path, tmp_path, max_tokens=8192)
    assert big["files"] == 60 and big["truncated"] is False
    assert big["tokens"] <= 8192


def test_handler_clamps_max_tokens(tmp_path: Path) -> None:
    for i in range(40):
        _write(tmp_path, f"m{i}.py", f"def function_number_{i}(alpha: int, beta: str) -> bool:\n    pass\n")
    ws = Workspace.from_path(tmp_path)
    tiny = rm.repo_map(ws, {"max_tokens": 10})
    assert 0 < tiny["tokens"] <= rm.MIN_MAX_TOKENS
    assert tiny["files"] > 0
    default = rm.repo_map(ws, {"max_tokens": "not a number"})
    assert default["tokens"] <= rm.DEFAULT_MAX_TOKENS


# ── Cache ────────────────────────────────────────────────────────────


def test_unchanged_files_are_not_reparsed(tmp_path: Path, monkeypatch) -> None:
    _ranking_repo(tmp_path)
    calls: list[str] = []
    real_parse = rm._parse_file

    def counting_parse(text: str, lang: str):
        calls.append(lang)
        return real_parse(text, lang)

    monkeypatch.setattr(rm, "_parse_file", counting_parse)
    rm.build_repo_map(tmp_path, tmp_path)
    assert len(calls) == 6
    rm.build_repo_map(tmp_path, tmp_path, max_tokens=512, focus=["alpha"])
    assert len(calls) == 6  # all cache hits

    edited = tmp_path / "pkg" / "lonely.py"
    before = edited.stat().st_mtime_ns
    edited.write_text("def lonely_function() -> None:\n    pass\n\ndef added_later() -> int:\n    return 1\n")
    os.utime(edited, ns=(before + 2_000_000_000, before + 2_000_000_000))
    out = rm.build_repo_map(tmp_path, tmp_path)
    assert len(calls) == 7  # only the edited file
    assert "def added_later() -> int" in out["map"]


# ── Paths and walking ────────────────────────────────────────────────


def test_paths_outside_the_workspace_are_refused(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws"
    _write(ws_root, "sub/a.py", "def inside_function() -> None:\n    pass\n")
    _write(tmp_path, "outside/b.py", "def outside_function() -> None:\n    pass\n")
    (ws_root / "escape").symlink_to(tmp_path / "outside", target_is_directory=True)
    ws = Workspace.from_path(ws_root)

    for bad in ("..", "../outside", str(tmp_path / "outside"), "escape"):
        out = rm.repo_map(ws, {"path": bad})
        assert "outside the workspace" in out.get("error", ""), bad
    assert "not found" in rm.repo_map(ws, {"path": "missing"})["error"]
    assert "Not a directory" in rm.repo_map(ws, {"path": "sub/a.py"})["error"]

    ok = rm.repo_map(ws, {"path": "sub"})
    assert ok["path"] == "sub"
    assert "sub/a.py:" in ok["map"]


def test_defaults_to_current_directory(tmp_path: Path) -> None:
    _write(tmp_path, "one/a.py", "def first_function() -> None:\n    pass\n")
    _write(tmp_path, "two/b.py", "def second_function() -> None:\n    pass\n")
    ws = Workspace.from_path(tmp_path)
    ws.change_cwd("two")
    out = rm.repo_map(ws, {})
    assert out["path"] == "two"
    assert "two/b.py:" in out["map"] and "one/a.py" not in out["map"]


def test_excluded_hidden_and_ignored_dirs_are_skipped(tmp_path: Path, monkeypatch) -> None:
    _write(tmp_path, "src/real.py", "def real_function() -> None:\n    pass\n")
    _write(tmp_path, "node_modules/pkg/index.js", "export function vendored() {}\n")
    _write(tmp_path, ".git/hooks/hook.py", "def git_hook() -> None:\n    pass\n")
    _write(tmp_path, ".hidden/secret.py", "def hidden_function() -> None:\n    pass\n")
    _write(tmp_path, "build/out.py", "def built_function() -> None:\n    pass\n")
    _write(tmp_path, "generated/gen.py", "def generated_function() -> None:\n    pass\n")
    _write(tmp_path, ".gitignore", "generated/\n")
    _write(tmp_path, "ext/.gitignore", "out/\n")
    _write(tmp_path, "ext/out/bundle.js", "export function bundled() {}\n")
    _write(tmp_path, "src/app.min.js", "function minified(){}\n")
    _write(tmp_path, "src/huge.py", "def huge_function() -> None:\n    pass\n" + "#" * 500)
    monkeypatch.setattr(rm, "MAX_FILE_BYTES", 400)
    out = rm.build_repo_map(tmp_path, tmp_path)
    assert out["total_files"] == 1
    assert _file_order(out["map"]) == ["src/real.py"]


def test_empty_directory_returns_note(tmp_path: Path) -> None:
    _write(tmp_path, "README.md", "# nothing to map\n")
    out = rm.build_repo_map(tmp_path, tmp_path)
    assert out["map"] == "" and out["files"] == 0
    assert "No Python/TS/JS/Rust/Go definitions" in out["note"]


# ── Registration and modes ───────────────────────────────────────────


def test_registered_in_native_registry(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/mod.py", "class RegisteredThing:\n    pass\n")
    registry = build_native_registry(Workspace.from_path(tmp_path))
    spec = registry.get("repo_map")
    assert spec.permission == Permission.READ_ONLY
    assert spec.kind == "native"
    assert {p.name for p in spec.params} == {"path", "max_tokens", "focus"}
    assert not any(p.required for p in spec.params)
    out = registry.handler("repo_map")({})
    assert "pkg/mod.py:\n│class RegisteredThing:" in out["map"]
    json.dumps(out)  # tool results must serialise


def test_description_examples_use_declared_params() -> None:
    spec = rm.REPO_MAP_SPEC
    names = {p.name for p in spec.params}
    examples = re.findall(r"Example:\s*repo_map\s*(\{[^\n]*\})", spec.description)
    used: set[str] = set()
    for raw in examples:
        used |= set(json.loads(raw))
    assert used == names
    assert all(name in spec.description for name in names)


@pytest.mark.parametrize("mode", ["agent", "ask", "plan"])
def test_whitelisted_in_coding_modes(mode: str) -> None:
    allowed = whitelist_for(mode)
    assert allowed is None or "repo_map" in allowed


def test_visible_to_the_agent_loop(tmp_path: Path) -> None:
    from codeagents.core.orchestrator import AgentCore

    agent = AgentCore.from_workspace(tmp_path)
    try:
        for mode in ("agent", "ask", "plan"):
            names = {s.name for s in agent._agent_tools_as_specs(
                allowed_permissions={Permission.READ_ONLY}, mode=mode
            )}
            assert "repo_map" in names, mode
    finally:
        agent.shutdown()
