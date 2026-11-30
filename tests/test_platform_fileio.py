from concurrent.futures import ThreadPoolExecutor
from stat import S_IMODE
from threading import Barrier, Event

import pytest

from codeagents.platform import fileio


def test_concurrent_replacements_publish_complete_files(tmp_path, monkeypatch):
    target = tmp_path / "config"
    target.write_text("old", encoding="utf-8")
    bodies = ("а" * 8192, "β" * 16384)
    ready = Barrier(2, timeout=5)
    completed = []
    replace = fileio.os.replace

    def publish(temporary, path):
        assert target.read_text(encoding="utf-8") == "old"
        ready.wait()
        body = temporary.read_text(encoding="utf-8")
        replace(temporary, path)
        completed.append((temporary, body))

    monkeypatch.setattr(fileio.os, "replace", publish)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda body: fileio.replace_text(target, body), bodies))

    temporaries = {temporary for temporary, _ in completed}
    assert len(temporaries) == 2
    assert tmp_path / ".codeagents-write.tmp" in temporaries
    assert {body for _, body in completed} == set(bodies)
    assert target.read_text(encoding="utf-8") in bodies
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("winner", ["write", "seed"])
def test_first_read_preserves_concurrent_publication(tmp_path, monkeypatch, winner):
    target = tmp_path / "config"
    seed = tmp_path / "seed"
    seed.write_text("default", encoding="utf-8")
    other_seed = tmp_path / "other"
    other_seed.write_text("winner", encoding="utf-8")
    ready, resume = Event(), Event()
    link = fileio.os.link

    def publish(temporary, path):
        if temporary.read_text(encoding="utf-8") == "default":
            ready.set()
            assert resume.wait(timeout=5)
        link(temporary, path)

    monkeypatch.setattr(fileio.os, "link", publish)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(fileio.ensure_seeded, target, seed)
        try:
            assert ready.wait(timeout=5)
            assert not target.exists()
            if winner == "seed":
                assert fileio.ensure_seeded(target, other_seed) == target
            else:
                fileio.replace_text(target, "winner")
        finally:
            resume.set()
        assert pending.result(timeout=5) == target

    assert target.read_text(encoding="utf-8") == "winner"
    assert set(tmp_path.iterdir()) == {target, seed, other_seed}


@pytest.mark.parametrize(
    ("publish", "body"),
    [(fileio.replace_text, "replacement"), (fileio.replace_bytes, b"replacement")],
)
def test_publication_failure_leaves_previous_file_and_cleans_up(tmp_path, monkeypatch, publish, body):
    target = tmp_path / "config"
    target.write_text("old", encoding="utf-8")
    seed = tmp_path / "seed"
    seed.write_text("default", encoding="utf-8")
    missing = tmp_path / "missing"

    def fail(*args):
        raise PermissionError("publication denied")

    monkeypatch.setattr(fileio.os, "replace", fail)
    monkeypatch.setattr(fileio.os, "link", fail)
    with pytest.raises(PermissionError, match="publication denied"):
        publish(target, body)
    assert fileio.ensure_seeded(missing, seed) == seed
    assert target.read_text(encoding="utf-8") == "old"
    assert set(tmp_path.iterdir()) == {target, seed}


def test_new_files_use_normal_creation_mode(tmp_path):
    regular = tmp_path / "regular"
    regular.write_text("seed", encoding="utf-8")
    expected = S_IMODE(regular.stat().st_mode)
    target = tmp_path / "target"
    assert fileio.ensure_seeded(target, regular) == target
    assert S_IMODE(target.stat().st_mode) == expected

    target.chmod(expected ^ 0o200)
    fileio.replace_text(target, "updated")
    assert S_IMODE(target.stat().st_mode) == expected


def test_occupied_fast_path_is_preserved(tmp_path):
    occupied = tmp_path / ".codeagents-write.tmp"
    occupied.write_text("another writer", encoding="utf-8")
    target = tmp_path / "target"
    fileio.replace_text(target, "replacement")
    seed = tmp_path / "seed"
    seed.write_text("default", encoding="utf-8")
    seeded = tmp_path / "seeded"
    assert fileio.ensure_seeded(seeded, seed) == seeded
    assert target.read_text(encoding="utf-8") == "replacement"
    assert seeded.read_text(encoding="utf-8") == "default"
    assert occupied.read_text(encoding="utf-8") == "another writer"
    assert set(tmp_path.iterdir()) == {occupied, target, seed, seeded}


def test_target_can_use_fast_path_name(tmp_path):
    target = tmp_path / ".codeagents-write.tmp"
    fileio.replace_text(target, "replacement")
    assert target.read_text(encoding="utf-8") == "replacement"
    assert list(tmp_path.iterdir()) == [target]
