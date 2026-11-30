"""Foreground bash owns remaining members of its process group until return."""

import json
import shlex
import subprocess
import sys

import psutil
import pytest

from codeagents.core.workspace import Workspace
from codeagents.tools.shell import dangerous_shell


@pytest.mark.parametrize(("private_pipes", "new_session", "ignore_term", "code"), [
    (True, False, False, 0),     # No inherited writers to reveal the orphan.
    (False, False, True, 7),     # Held pipes, SIGTERM ignored, preserve a failing exit code.
    (False, True, False, 0),     # Outside the group, still holding our pipes.
])
def test_python_launcher_exits_before_sleep(tmp_path, private_pipes, new_session, ignore_term, code):
    script = tmp_path / "launch.py"
    script.write_text(
        "import os, signal, subprocess, sys, json, psutil\n"
        "from pathlib import Path\n"
        f"if {ignore_term}: signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"streams = dict(stdout=subprocess.PIPE, stderr=subprocess.PIPE) if {private_pipes} else {{}}\n"
        f"p = subprocess.Popen('exec /bin/sleep 20', shell=True, start_new_session={new_session}, **streams)\n"
        "identity = [p.pid, psutil.Process(p.pid).create_time(), os.getpgid(p.pid), os.getpgrp()]\n"
        "Path('sleep.json').write_text(json.dumps(identity))\n"
        "print('launcher finished')\n"
        f"sys.exit({code})\n"
    )
    ws = Workspace.from_path(tmp_path)
    with subprocess.Popen(["/bin/sleep", "20"], start_new_session=True) as other:
        try:
            result = dangerous_shell(ws, {"command": f"{shlex.quote(sys.executable)} launch.py",
                                          "timeout": 3, "sandbox": False})
            assert result["exit_code"] == code, result
            assert result["stdout"] == "launcher finished"
            assert result["stderr"] == ""
            pid, birth, group, launcher_group = json.loads((tmp_path / "sleep.json").read_text())
            assert (group != launcher_group) == new_session
            if new_session:
                assert "hint" not in result
                assert _live_process(pid, birth) is not None
            else:
                assert str(group) in result["hint"] and "background=true" in result["hint"]
                assert _live_process(pid, birth) is None
            assert other.poll() is None
        finally:
            other.terminate()
            record = tmp_path / "sleep.json"
            if record.exists():
                pid, birth, *_ = json.loads(record.read_text())
                survivor = _live_process(pid, birth)
                if survivor:
                    survivor.kill()


def _live_process(pid, birth):
    try:
        process = psutil.Process(pid)
        if process.create_time() == birth and process.status() != psutil.STATUS_ZOMBIE:
            return process
    except psutil.NoSuchProcess:
        pass
    return None


def test_supervised_foreground_workers_keep_their_output(tmp_path):
    # Exercise simultaneous pipes beyond kernel buffer capacity, newline
    # conversion and an explicit wait before the shell exits.
    script = tmp_path / "writer.py"
    script.write_text(
        "import sys\n"
        "for _ in range(40):\n"
        "    for stream in (sys.stdout.buffer, sys.stderr.buffer):\n"
        "        stream.write(b'X' * 3000 + b'\\r\\n')\n"
        "        stream.flush()\n"
    )
    result = dangerous_shell(Workspace.from_path(tmp_path), {
        "command": f'{shlex.quote(sys.executable)} writer.py & wait "$!"', "sandbox": False,
    })
    assert result["exit_code"] == 0 and "hint" not in result
    expected = ("X" * 3000 + "\n") * 40
    assert result["stdout"] == expected.rstrip("\n")
    assert result["stderr"] == expected
