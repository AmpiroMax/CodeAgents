"""Exercise the macOS installer with synthetic build outputs and real signing."""

import fcntl
import json
import os
import plistlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS app installer")
ROOT = Path(__file__).resolve().parents[1]

BUILD_TOOL = """#!/bin/bash
set -euo pipefail
tool="${0##*/}"
if [[ "${FAIL_STAGE:-}" = "$tool:${1:-}" || "${FAIL_STAGE:-}" = "$tool" ]]; then
  echo "Injected failure: $tool ${1:-}" >&2
  exit 42
fi
case "$tool" in
  cargo) mkdir -p target/release; cp /usr/bin/true target/release/ca-services ;;
  npm)
    if [[ "$1" = run ]]; then
      mkdir -p dist
      printf '%s\\n' "$BUILD_LABEL" > dist/index.html
      if [[ "${EMPTY_GUI:-}" = 1 ]]; then : > dist/index.html; fi
    fi ;;
  swiftc)
    if [[ -n "${WAIT_AT_SWIFTC:-}" ]]; then
      touch "$WAIT_AT_SWIFTC/ready"
      while [[ ! -e "$WAIT_AT_SWIFTC/release" ]]; do sleep 0.02; done
    fi
    cp /bin/sleep "$3" ;;
  swift) printf 'icon source' > "$2" ;;
  sips) printf 'icon size' > "${@: -1}" ;;
  iconutil) printf 'icns fixture' > "${@: -1}" ;;
  security)
    printf '%s\\n' "${SIGN_IDENTITIES:-}"
    ;;
  codesign)
    if [[ "${1:-}" = --display && "${MOCK_CERTIFICATE_BUNDLE:-}" = "${@: -1}" ]]; then
      if [[ "$2" = --requirements ]]; then
        printf 'designated => %s\\n' "$MOCK_DR"
      else
        printf 'Authority=Test Signing Certificate\\n' >&2
      fi
      exit 0
    fi
    if [[ "${1:-}" = --force && "$3" != - ]]; then
      printf '%s\\n' "$3" >> "$SIGN_LOG"
      if [[ "$4" = --requirements ]]; then
        cat "$5" >> "$SIGN_LOG"
      fi
      exec /usr/bin/codesign --force --sign - "${@: -1}"
    fi
    if [[ "$#" -ge 3 && "${@: -3:1}" = --test-requirement ]]; then
      [[ "${@: -2:1}" = "$MOCK_DR" ]] || exit 43
      tail -2 "$SIGN_LOG" | head -1 | grep -Fxq "$COMPATIBLE_IDENTITY"
      exit $?
    fi
    exec /usr/bin/codesign "$@"
    ;;
esac
"""


@pytest.fixture
def installer(tmp_path):
    tools = tmp_path / "build tools"
    tools.mkdir()
    shim = tools / "build-tool"
    shim.write_text(BUILD_TOOL)
    shim.chmod(0o755)
    for tool in ("cargo", "npm", "swiftc", "swift", "sips", "iconutil", "codesign", "security"):
        (tools / tool).symlink_to(shim)
    root = tmp_path / "checkout with spaces"
    for source in ("scripts/install_app.sh", "scripts/macos/install_bundle.py", "set_version",
                   "src/codeagents/_version.py", "gui/package.json", "gui/package-lock.json"):
        target = root / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / source, target)
    python = root / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to("/usr/bin/true")  # This fixture never runs pip.
    env = {
        **os.environ,
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
        "CODEAGENTS_APP_INSTALL_DIR": "Apps with spaces",
        "CODEAGENTS_SIGN_IDENTITY": "",
        "SIGN_IDENTITIES": "",
        "CODEAGENTS_APP_ROOT": str(tmp_path / "root & <project>"),
    }
    destination = root / env["CODEAGENTS_APP_INSTALL_DIR"] / "CodeAgents.app"

    def command(label, **changes):
        return ["bash", str(root / "scripts/install_app.sh")], {**env, "BUILD_LABEL": label, **changes}

    return root, destination, command


def install(command, label, **changes):
    args, env = command(label, **changes)
    return subprocess.run(args, env=env, capture_output=True, text=True, timeout=20)


def assert_bundle(bundle, label):
    assert (bundle / "Contents/Resources/gui/index.html").read_text().strip() == label
    subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", bundle], check=True)


def test_bumped_version_reaches_bundle_and_drift_stops_install(installer):
    root, bundle, command = installer
    subprocess.run([root / "set_version", "4", "2", "7"], check=True)
    installed = install(command, "versioned")
    assert installed.returncode == 0, installed.stderr
    with (bundle / "Contents/Info.plist").open("rb") as stream:
        info = plistlib.load(stream)
    assert info["CFBundleVersion"] == info["CFBundleShortVersionString"] == "4.2.7"
    lock = root / "gui/package-lock.json"
    metadata = json.loads(lock.read_text())
    metadata["packages"][""]["version"] = "4.2.6"
    lock.write_text(json.dumps(metadata))
    rejected = install(command, "stale")
    assert rejected.returncode != 0 and "package-lock.json" in rejected.stderr
    assert_bundle(bundle, "versioned")


def test_replaces_a_signed_bundle_without_stopping_its_process(installer):
    _, bundle, command = installer
    installed = install(command, "first")
    assert installed.returncode == 0, installed.stderr
    assert_bundle(bundle, "first")
    original = bundle.stat().st_ino
    with (bundle / "Contents/Info.plist").open("rb") as stream:
        assert plistlib.load(stream)["CodeAgentsRoot"].endswith("root & <project>")
    process = subprocess.Popen([bundle / "Contents/MacOS/CodeAgents", "30"])
    try:
        replaced = install(command, "second", CODEAGENTS_APP_INSTALL_DIR=str(bundle.parent))
        assert replaced.returncode == 0, replaced.stderr
        assert bundle.stat().st_ino != original
        assert_bundle(bundle, "second")
        assert process.poll() is None
        assert not list(bundle.parent.glob(".CodeAgents.install.*"))
    finally:
        process.terminate()
        process.wait(timeout=5)


@pytest.mark.parametrize("failure", [
    {"FAIL_STAGE": "swiftc"},
    {"FAIL_STAGE": "iconutil"},
    {"EMPTY_GUI": "1"},
    {"FAIL_STAGE": "codesign:--force"},
    {"FAIL_STAGE": "codesign:--verify"},
])
def test_failed_build_preserves_the_installed_bundle(installer, failure):
    _, bundle, command = installer
    assert install(command, "working").returncode == 0
    inode = bundle.stat().st_ino
    failed = install(command, "broken", **failure)
    assert failed.returncode != 0
    assert "Установлено:" not in failed.stdout
    assert bundle.stat().st_ino == inode
    assert_bundle(bundle, "working")
    assert not list(bundle.parent.glob(".CodeAgents.install.*"))


def test_publish_failure_keeps_a_symlink_and_its_target(installer, tmp_path):
    _, bundle, command = installer
    target = tmp_path / "external bundle directory"
    target.mkdir()
    (target / "marker").write_text("unchanged")
    bundle.parent.mkdir()
    bundle.symlink_to(target, target_is_directory=True)
    failed = install(command, "new")
    assert failed.returncode != 0
    assert "Expected an app bundle directory" in failed.stderr
    assert bundle.is_symlink()
    assert (bundle / "marker").read_text() == "unchanged"
    assert not list(bundle.parent.glob(".CodeAgents.install.*"))


def test_installers_serialize_the_shared_build_and_publish_complete_bundles(installer, tmp_path):
    root, bundle, command = installer
    assert install(command, "old").returncode == 0
    args, env = command("first writer", WAIT_AT_SWIFTC=str(tmp_path))
    first = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    second = None
    try:
        deadline = time.monotonic() + 5
        while not (tmp_path / "ready").exists():
            assert first.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        with (root / "build/.app-install.lock").open() as stream:
            with pytest.raises(BlockingIOError):
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args, env = command("second writer")
        second = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert_bundle(bundle, "old")
        (tmp_path / "release").touch()
        deadline = time.monotonic() + 10
        html = bundle / "Contents/Resources/gui/index.html"
        while first.poll() is None or second.poll() is None:
            assert html.read_text().strip() in {"old", "first writer", "second writer"}
            assert time.monotonic() < deadline
            time.sleep(0.002)
        assert first.returncode == 0, first.communicate()[1]
        assert second.returncode == 0, second.communicate()[1]
        assert_bundle(bundle, "second writer")
        assert not list(bundle.parent.glob(".CodeAgents.install.*"))
    finally:
        (tmp_path / "release").touch()
        for process in (first, second):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=5)


def test_two_checkouts_can_publish_to_the_same_empty_destination(installer, tmp_path):
    root, bundle, command = installer
    second_root = tmp_path / "another checkout"
    shutil.copytree(root, second_root, symlinks=True)
    builds = [
        ("first build", root / "scripts/install_app.sh"),
        ("second build", second_root / "scripts/install_app.sh"),
    ]
    processes = []
    try:
        for label, script in builds:
            gate = tmp_path / label
            gate.mkdir()
            _, env = command(label, WAIT_AT_SWIFTC=str(gate), CODEAGENTS_APP_INSTALL_DIR=str(bundle.parent))
            process = subprocess.Popen(["bash", script], env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True)
            processes.append((process, gate))
        deadline = time.monotonic() + 5
        while not all((gate / "ready").exists() for _, gate in processes):
            assert all(process.poll() is None for process, _ in processes)
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert not bundle.exists()
        for _, gate in processes:
            (gate / "release").touch()
        for process, _ in processes:
            _, stderr = process.communicate(timeout=10)
            assert process.returncode == 0, stderr
        label = (bundle / "Contents/Resources/gui/index.html").read_text().strip()
        assert label in {"first build", "second build"}
        assert_bundle(bundle, label)
        assert not list(bundle.parent.glob(".CodeAgents.install.*"))
    finally:
        for process, gate in processes:
            (gate / "release").touch()
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)


DEVELOPMENT = "A" * 40
DEVELOPER_ID = "B" * 40
IDENTITIES = (
    f'  1) {DEVELOPMENT} "Apple Development: Test"\n'
    f'  2) {DEVELOPER_ID} "Developer ID Application: Test"\n'
    "     2 valid identities found"
)
DR = 'identifier "local.codeagents.app" and anchor apple generic'


@pytest.mark.parametrize("explicit, expected", [("", DEVELOPER_ID), ("Explicit Identity", "Explicit Identity")])
def test_selects_signing_identity(installer, tmp_path, explicit, expected):
    _, bundle, command = installer
    log = tmp_path / "sign.log"
    result = install(command, "signed", SIGN_IDENTITIES=IDENTITIES, SIGN_LOG=str(log),
                     CODEAGENTS_SIGN_IDENTITY=explicit)
    assert result.returncode == 0, result.stderr
    assert log.read_text().splitlines() == [expected, expected]
    assert_bundle(bundle, "signed")


@pytest.mark.parametrize("explicit, available, succeeds", [
    ("", IDENTITIES, True),
    ("Compatible Identity", "", True),
    ("Wrong Identity", IDENTITIES, False),
    ("", "", False),
    ("-", IDENTITIES, False),
])
def test_update_requires_compatible_certificate_and_preserves_dr(
    installer, tmp_path, explicit, available, succeeds,
):
    _, bundle, command = installer
    first = install(command, "previous")
    assert first.returncode == 0, first.stderr
    assert "privacy permissions may need to be granted again" in first.stderr
    inode = bundle.stat().st_ino
    log = tmp_path / "sign.log"
    result = install(command, "updated", CODEAGENTS_SIGN_IDENTITY=explicit,
                     SIGN_IDENTITIES=available, SIGN_LOG=str(log), MOCK_DR=DR,
                     MOCK_CERTIFICATE_BUNDLE=str(bundle),
                     COMPATIBLE_IDENTITY=explicit if succeeds and explicit else DEVELOPMENT)
    assert (result.returncode == 0) == succeeds, result.stderr
    assert "Signing ad hoc" not in result.stderr
    if succeeds:
        lines = log.read_text().splitlines()
        expected = [explicit, explicit] if explicit else [DEVELOPER_ID, DEVELOPER_ID,
                                                            f"designated => {DR}", DEVELOPMENT, DEVELOPMENT]
        assert lines == [*expected, f"designated => {DR}"]
        assert_bundle(bundle, "updated")
    else:
        assert bundle.stat().st_ino == inode
        assert_bundle(bundle, "previous")
        if explicit == "Wrong Identity":
            assert log.read_text().splitlines() == [explicit, explicit, f"designated => {DR}"]
        else:
            assert not log.exists()


def test_rejects_identifier_only_installed_requirement(installer):
    _, bundle, command = installer
    first = install(command, "previous")
    assert first.returncode == 0, first.stderr
    result = install(command, "updated", MOCK_CERTIFICATE_BUNDLE=str(bundle),
                     MOCK_DR='identifier "local.codeagents.app"')
    assert result.returncode != 0
    assert "identifier-only" in result.stderr
    assert_bundle(bundle, "previous")
