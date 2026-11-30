"""Bounded command output and shell metadata use independent channels."""

import shlex
import sys

import pytest

from codeagents.core.cancellation import run_cancelled
from codeagents.core.workspace import Workspace
from codeagents.tools import shell
from codeagents.tools.filesystem import edit_file
from codeagents.tools.shell import MAX_CAPTURE_CHARS, dangerous_shell


@pytest.mark.parametrize("sandbox", [False, True])
def test_large_unicode_pipeline_preserves_cwd_and_stage_codes(tmp_path, monkeypatch, sandbox):
    monkeypatch.setenv("CODEAGENTS_BASH_SANDBOX", "1")
    folder = tmp_path / "каталог\tс пробелами\n"
    folder.mkdir()
    writer = tmp_path / "writer.py"
    writer.write_text(
        "import sys\n"
        "for _ in range(71):\n"
        "    sys.stdout.buffer.write(('Я' * 3000 + '\\r\\n').encode())\n"
        "    sys.stderr.buffer.write(('界' * 3000 + '\\r').encode())\n"
        "sys.exit(3)\n"
    )
    ws = Workspace.from_path(tmp_path)
    result = dangerous_shell(ws, {
        "command": f"cd {shlex.quote(folder.name)}; {shlex.quote(sys.executable)} ../writer.py | /bin/cat",
        "sandbox": sandbox,
    })
    assert result["exit_code"] == 0
    assert result["cwd"] == str(folder.resolve())
    assert result["pipeline_exit_codes"] == [3, 0]
    for stream, character in (("stdout", "Я"), ("stderr", "界")):
        full = (character * 3000 + "\n") * 71
        expected = full[:MAX_CAPTURE_CHARS] + f"\n…[{len(full) - MAX_CAPTURE_CHARS} chars truncated]"
        assert result[stream] == expected
    following = dangerous_shell(ws, {"command": "pwd", "sandbox": sandbox})
    assert following["stdout"] == str(folder.resolve()).rstrip("\n")
    (folder / "probe.txt").write_text("old\n")
    (tmp_path / "probe.txt").write_text("old\n")
    edit_file(ws, {"path": "probe.txt", "old_text": "old", "new_text": "new"})
    assert (folder / "probe.txt").read_text() == "new\n"
    assert (tmp_path / "probe.txt").read_text() == "old\n"


def test_stdout_is_never_interpreted_as_shell_metadata(tmp_path):
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    literal = "__CODEAGENTS_CWD__=12 34\t" + str(decoy.resolve())
    ws = Workspace.from_path(tmp_path)
    result = dangerous_shell(ws, {
        "command": f"printf '%s\\n' {shlex.quote(literal)}; exit 7", "sandbox": False,
    })
    assert result["exit_code"] == 7
    assert result["cwd"] == str(tmp_path.resolve())
    assert "pipeline_exit_codes" not in result
    assert result["stdout"] == literal + "\n"


def test_metadata_uses_physical_pwd_and_preserves_pipefail_under_xtrace(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    result = dangerous_shell(Workspace.from_path(tmp_path), {
        "command": "cd sub; PWD=/; IFS=:; set -x -o pipefail; (exit 7) | /bin/cat",
        "sandbox": False,
    })
    assert result["exit_code"] == 7
    assert result["pipeline_exit_codes"] == [7, 0]
    assert result["cwd"] == str(sub.resolve())
    assert result["stdout"] == ""
    assert "+ exit 7" in result["stderr"]
    assert "__ca_" not in result["stderr"]
    assert "codeagents-shell-" not in result["stderr"]


def test_capture_counts_split_utf8_and_crlf_without_growing_prefix(monkeypatch):
    monkeypatch.setattr(shell, "MAX_CAPTURE_CHARS", 3)
    capture = shell._OutputCapture("utf-8")
    for chunk in (b"A\r", b"\n\xe7", b"\x95", b"\x8c\r", b"\nB"):
        capture.feed(chunk)
    for _ in range(10):
        capture.feed(b"X" * 8192)
        assert capture.prefix.tell() == 3
    assert capture.finish() == "A\n界\n…[81922 chars truncated]"


def test_shell_exit_trap_can_still_write_stderr(tmp_path):
    result = dangerous_shell(Workspace.from_path(tmp_path), {
        "command": "trap 'echo cleanup >&2' EXIT; false", "sandbox": False,
    })
    assert result["exit_code"] == 1
    assert result["stderr"] == "cleanup\n"


@pytest.mark.parametrize(("cancel", "code", "diagnostic"), [
    (True, 130, "Command cancelled."),
    (False, 124, "Command timed out"),
])
def test_interrupted_verbose_command_keeps_previous_cwd(tmp_path, cancel, code, diagnostic):
    sub = tmp_path / "sub"
    sub.mkdir()
    ready = sub / "ready"
    script = (
        f"import pathlib, sys, time; print('X' * {MAX_CAPTURE_CHARS + 4096}, flush=True); "
        "pathlib.Path('ready').touch(); time.sleep(20)"
    )
    ws = Workspace.from_path(tmp_path)
    context = run_cancelled.set(ready.exists if cancel else None)
    try:
        result = dangerous_shell(ws, {
            "command": f"cd sub; {shlex.quote(sys.executable)} -c {shlex.quote(script)}",
            "sandbox": False, "timeout": 3 if cancel else 1,
        })
    finally:
        run_cancelled.reset(context)
    assert result["exit_code"] == code
    assert result["cwd"] == str(tmp_path.resolve())
    assert result["stdout"] == "X" * MAX_CAPTURE_CHARS + "\n…[4097 chars truncated]"
    assert diagnostic in result["stderr"]
    assert "pipeline_exit_codes" not in result
