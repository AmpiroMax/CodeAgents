import sys
import threading
import time
from pathlib import Path

import pytest

from codeagents.core.cancellation import run_cancelled
from codeagents.core.orchestrator import AgentCore
from codeagents.core.shell_inspection import inspection_script
from codeagents.tools.shell import _run


def test_inspect_game_dependencies(tmp_path: Path):
    (tmp_path / "Config.hpp").write_text("#define SFML_VERSION_MAJOR 2\n")
    agent = AgentCore.from_workspace(tmp_path)
    args = {"command": f'I={tmp_path}; ls -la "$I" 2>/dev/null; grep -m1 "VERSION" $I/Config.hpp | head -1'}
    result = agent.call_tool("bash", args)
    assert not result.confirmation_required
    assert result.result["exit_code"] == 0
    assert "Config.hpp" in result.result["stdout"]
    assert "#define SFML_VERSION_MAJOR 2" in result.result["stdout"]


@pytest.mark.parametrize("script", [
    "find ./include -name 'Graphics.hpp' -o -name '*.a' -type f 2>/dev/null | head -20",
    "F=/opt/SFML; nm -gU \"$F\" 2>/dev/null | grep -i 'sfml' | head -5; otool -L \"$F\"",
    "ls; echo 'label; with literal | and >'; wc -l README.md",
])
def test_readonly_script(script):
    assert inspection_script(script)


@pytest.mark.parametrize("script", [
    "ls && mkdir target", "find . -delete", "find . -exec touch out +",
    "ls > out", "ls | tee out", "head $(touch out)", "ls <(touch out)",
    "ls &", "rg --pre tool .", "file -C", "head /dev/null 2>/dev/null > out",
    "PATH=/tmp; ls", "ls; eval ls", "git clean -fd", "find / -name game",
    "echo no || F=/foo; ls $F", "ls ./bin/*", "nm @options", "ls --color | sh",
])
def test_unknown_or_effectful_script_stays_on_approval_path(script):
    assert inspection_script(script) is None


def test_inspection_cannot_authorize_background_or_unsandboxed(tmp_path: Path):
    agent = AgentCore.from_workspace(tmp_path)
    for extra in ({"background": True}, {"sandbox": False}):
        assert agent.call_tool("bash", {"command": "ls", **extra}).confirmation_required


def test_interrupt_returns_from_an_in_flight_shell_command(tmp_path: Path):
    stop = threading.Event()
    timer = threading.Timer(0.2, stop.set)
    token = run_cancelled.set(stop.is_set)
    started = time.monotonic()
    try:
        timer.start()
        result = _run([sys.executable, "-c", "import time; time.sleep(10)"], cwd=tmp_path)
        assert result["exit_code"] == 130
        assert time.monotonic() - started < 3
    finally:
        timer.cancel()
        timer.join()
        run_cancelled.reset(token)
