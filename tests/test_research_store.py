from __future__ import annotations

from pathlib import Path

from codeagents.stores.research import (
    ResearchReport,
    ResearchSection,
    ResearchStore,
)


def test_create_and_load_round_trip(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    rep = store.create(chat_id="c1", query="Compare FastAPI and Litestar")
    assert rep.id
    assert rep.status == "created"
    assert rep.created_ts > 0

    loaded = store.load("c1", rep.id)
    assert loaded.id == rep.id
    assert loaded.query == "Compare FastAPI and Litestar"


def test_set_status_persists(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    rep = store.create(chat_id="c1", query="x")
    store.set_status("c1", rep.id, "researching")
    assert store.load("c1", rep.id).status == "researching"


def test_save_section(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    rep = store.create(chat_id="c1", query="x")
    rep.outline = [ResearchSection(title="Intro"), ResearchSection(title="Comparison")]
    store.save(rep)

    new_section = ResearchSection(
        title="Intro",
        questions=["What is X?"],
        draft="Body of the intro.",
        status="drafted",
    )
    store.save_section("c1", rep.id, index=0, section=new_section)
    loaded = store.load("c1", rep.id)
    assert loaded.outline[0].draft == "Body of the intro."
    assert loaded.outline[0].status == "drafted"
    assert loaded.outline[1].title == "Comparison"


def test_clarify_round_trip(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    rep = store.create(chat_id="c1", query="x")
    rep.clarify_questions = ["Q1?", "Q2?", "Q3?"]
    rep.clarify_answers = [{"question": "Q1?", "answer": "A1"}]
    rep.clarify_skipped = False
    store.save(rep)

    loaded = store.load("c1", rep.id)
    assert loaded.clarify_questions == ["Q1?", "Q2?", "Q3?"]
    assert loaded.clarify_answers == [{"question": "Q1?", "answer": "A1"}]


def test_list_orders_newest_first(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    a = store.create(chat_id="c1", query="a")
    b = store.create(chat_id="c1", query="b")
    # b is created after a -> b should sort first.
    items = store.list("c1")
    assert [r.id for r in items] == [b.id, a.id]


def test_notes_jsonl_append_and_read(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    rep = store.create(chat_id="c1", query="x")
    store.append_note("c1", rep.id, {"claim": "X", "source": "https://a"})
    store.append_note("c1", rep.id, {"claim": "Y", "source": "https://b"})
    notes = list(store.iter_notes("c1", rep.id))
    assert [n["claim"] for n in notes] == ["X", "Y"]


def test_markdown_round_trip(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    rep = store.create(chat_id="c1", query="x")
    md = "# Report\n\nBody"
    p = store.write_markdown("c1", rep.id, md)
    assert p.exists()
    assert store.read_markdown("c1", rep.id) == md


def test_load_missing_raises(tmp_path: Path) -> None:
    store = ResearchStore(tmp_path)
    try:
        store.load("c1", "nonexistent")
    except FileNotFoundError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected FileNotFoundError")


def test_concurrent_status_and_section_edits_merge(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from codeagents.stores import research

    store = ResearchStore(tmp_path)
    other = ResearchStore(tmp_path)
    report = ResearchReport("report", "chat", "query", outline=[ResearchSection("Old")])
    store.save(report)
    writing, proceed, attempting = Event(), Event(), Event()
    write_json, wait_lock = research.write_json, research.wait_lock

    def pause_status_write(path, document):
        if document["status"] == "researching" and document["outline"][0]["title"] == "Old":
            writing.set()
            assert proceed.wait(timeout=5)
        write_json(path, document)

    def observe_lock(path):
        if writing.is_set():
            attempting.set()
        return wait_lock(path)

    monkeypatch.setattr(research, "write_json", pause_status_write)
    monkeypatch.setattr(research, "wait_lock", observe_lock)
    with ThreadPoolExecutor(max_workers=2) as pool:
        status = pool.submit(store.set_status, "chat", "report", "researching")
        try:
            assert writing.wait(timeout=5)
            section = pool.submit(
                other.save_section, "chat", "report", index=0, section=ResearchSection("New")
            )
            assert attempting.wait(timeout=5)
        finally:
            proceed.set()
        status.result(timeout=5)
        section.result(timeout=5)

    saved = store.load("chat", "report")
    assert saved.status == "researching"
    assert saved.outline[0].title == "New"
