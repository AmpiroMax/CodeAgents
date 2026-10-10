"""Evidence ledger: provenance, notes, references and verify_citations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.workspace import Workspace
from codeagents.tools import ParamSpec, ToolRegistry, ToolSpec
from codeagents.tools import evidence as E
from codeagents.tools import research as R
from codeagents.core.permissions import Permission

META = {
    "2403.12421": {
        "title": "Dexterous Functional Pre-Grasp Manipulation with Diffusion Policy",
        "authors": ["Tianhao Wu", "Yunchong Gan", "Mingdong Wu"],
        "year": 2024,
        "arxiv_id": "2403.12421",
    },
    "2403.12861": {
        "title": "D-Cubed: Latent Diffusion Trajectory Optimisation for Dexterous Deformable Manipulation",
        "authors": ["Jun Yamada", "Shaohong Zhong", "Jack Collins", "Ingmar Posner"],
        "year": 2024,
        "arxiv_id": "2403.12861",
    },
}
PAGE_S1 = (
    "--- Page 6 ---\nResults. Our pre-grasp policy achieves 72.64% success over 30+ "
    "object categories, and it transfers to the real Allegro hand."
)


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    chats = tmp_path / "chats"
    chats.mkdir()
    monkeypatch.setattr("codeagents.stores.chat.default_chats_dir", lambda: chats)
    calls: list[list[dict[str, Any]]] = []

    def fake_lookup(refs, workspace):
        calls.append(refs)
        return {r["ref"]: META.get(str(r.get("arxiv_id"))) for r in refs}

    monkeypatch.setattr(E, "_lookup", fake_lookup)
    w = Workspace.from_path(tmp_path)
    w.chat_id = "chat-7"
    w.lookups = calls  # type: ignore[attr-defined]
    yield w
    R.reset_runtime_factory()


def _open(ws: Workspace, url: str, text: str, **kw: Any) -> str:
    return E.EvidenceLedger.for_workspace(ws).record_open(url=url, via="read_pdf", text=text, **kw)


# ── ledger ────────────────────────────────────────────────────────────


def test_sources_get_stable_keys_across_url_forms(ws: Workspace) -> None:
    a = _open(ws, "https://arxiv.org/pdf/2403.12421v2", PAGE_S1, where="6")
    b = _open(ws, "https://arxiv.org/html/2403.12421", "more text", where="Method")
    c = _open(ws, "https://example.com/post", "a blog post")
    assert (a, b, c) == ("S1", "S1", "S2")
    ledger = E.EvidenceLedger.for_workspace(ws)
    src = ledger.sources()["S1"]
    assert src["url"] == "https://arxiv.org/abs/2403.12421" and src["arxiv_id"] == "2403.12421"
    assert src["opened"] and src["read"] == ["6", "Method"]
    assert ledger.resolve("[S1]") == "S1" and ledger.resolve("arXiv:2403.12421") == "S1"
    assert ledger.resolve("S9") is None
    assert ledger.root == ws.root / ".codeagents" / "notes" / "chat-7"
    _open(ws, "https://arxiv.org/abs/2403.12421", PAGE_S1)  # same text twice is stored once
    assert ledger.seen_text("S1").count("72.64%") == 1


def test_note_checks_quotes_against_the_text_read(ws: Workspace) -> None:
    _open(ws, "2403.12421", PAGE_S1)
    res = E.note(
        ws,
        {
            "source": "S1",
            "facts": [
                {"quote": "Our pre-grasp policy achieves 72.64% success over 30+ object categories",
                 "claim": "72.64% success", "where": "Results, p.6"},
                {"quote": "It reaches 90% on 80 objects.", "claim": "invented"},
            ],
        },
    )
    assert res["saved"] == 2 and res["notes_total"] == {"S1": 2}
    assert res["not_in_source"] == ["It reaches 90% on 80 objects."]
    rows = E.EvidenceLedger.for_workspace(ws).notes()
    assert rows[0]["verified"] is True and rows[0]["numbers"] == ["72.64%", "30"]
    assert rows[0]["section_or_page"] == "Results, p.6" and rows[0]["url"].endswith("2403.12421")
    assert rows[1]["verified"] is False
    assert set(rows[0]) >= {"source_id", "url", "section_or_page", "verbatim_quote", "numbers",
                            "claim", "ts"}


def test_note_rejects_unopened_sources_and_bad_quotes(ws: Workspace) -> None:
    res = E.note(ws, {"source": "2501.00001", "quote": "Something."})
    assert res["saved"] == 0 and "not opened" in res["error"]
    _open(ws, "2403.12421", PAGE_S1)
    res = E.note(ws, {"source": "S1", "quote": "x " * 800})
    assert "1-3 sentences" in res["error"]
    single = E.note(ws, {"source": "arxiv.org/abs/2403.12421", "quote": "transfers to the real Allegro hand"})
    assert single["saved"] == 1 and "warning" not in single


def test_read_notes_lists_sources_and_filters(ws: Workspace) -> None:
    _open(ws, "2403.12421", PAGE_S1, title="Pre-Grasp Paper")
    _open(ws, "2403.12861", "D-Cubed reaches 75% on folding.", title="D-Cubed")
    E.note(ws, {"source": "S1", "quote": "achieves 72.64% success", "where": "p.6"})
    E.note(ws, {"source": "S2", "quote": "D-Cubed reaches 75% on folding."})
    res = E.read_notes(ws, {})
    assert [s["key"] for s in res["sources"]] == ["S1", "S2"]
    assert [s["notes"] for s in res["sources"]] == [1, 1]
    assert res["notes"][0] == {"source": "S1", "where": "p.6", "quote": "achieves 72.64% success"}
    only = E.read_notes(ws, {"query": "folding"})
    assert [n["source"] for n in only["notes"]] == ["S2"]
    assert E.read_notes(ws, {"source": "S2"})["sources"][0]["title"] == "D-Cubed"
    assert "error" in E.read_notes(ws, {"source": "S7"})


def test_read_notes_stays_small(ws: Workspace) -> None:
    _open(ws, "2403.12421", "word " * 5000)
    for i in range(80):
        E.note(ws, {"source": "S1", "quote": f"word {i} " + "word " * 150})
    res = E.read_notes(ws, {})
    assert len(json.dumps(res, ensure_ascii=False)) <= E.READ_NOTES_MAX_CHARS
    assert res["total_notes"] == 80 and "hint" in res


# ── provenance on web_fetch ───────────────────────────────────────────


def test_web_fetch_is_wrapped_to_record_provenance(ws: Workspace) -> None:
    registry = ToolRegistry()
    pages = {
        "https://example.com/a": {"url": "https://example.com/a", "title": "A", "markdown": "Page A text."},
        "https://example.com/missing": {"error": "web_fetch failed"},
    }
    registry.register(
        ToolSpec(name="web_fetch", kind="native", permission=Permission.READ_ONLY, description="d",
                 params=(ParamSpec(name="url"),)),
        handler=lambda args: pages[args["url"]],
    )
    E.register_evidence_tools(registry, ws)
    E.register_evidence_tools(registry, ws)  # idempotent: no double wrapping
    ok = registry.handler("web_fetch")({"url": "https://example.com/a"})
    assert ok["cite_as"] == "S1" and ok["markdown"] == "Page A text."
    failed = registry.handler("web_fetch")({"url": "https://example.com/missing"})
    assert "cite_as" not in failed
    ledger = E.EvidenceLedger.for_workspace(ws)
    assert list(ledger.sources()) == ["S1"] and ledger.seen_text("S1") == "Page A text."
    assert {"note", "read_notes", "bibliography", "verify_citations"} <= {
        s.name for s in registry.list()
    }


def test_native_registry_wires_the_ledger_tools(tmp_path: Path) -> None:
    from codeagents.tools import build_native_registry

    registry = build_native_registry(Workspace.from_path(tmp_path))
    assert getattr(registry.handler("web_fetch"), "_records_provenance", False)
    for name in ("note", "read_notes", "bibliography", "verify_citations"):
        assert registry.get(name).permission == Permission.READ_ONLY


# ── references and verification ───────────────────────────────────────

REPORT = """# Pre-grasp and deformable manipulation

The pre-grasp policy reaches 72.6% success over 30 categories [S1].
D-Cubed folds cloth with 75% success [S2] and 92% on bags [S2].

## Источники
1. Liu et al., "Some invented title", arXiv:2403.12421 (2023)
"""


def test_save_report_renders_references_from_metadata(ws: Workspace) -> None:
    _open(ws, "2403.12421", PAGE_S1)
    _open(ws, "2403.12861", "D-Cubed folds cloth with 75% success.")
    res = R.save_report(ws, {"path": "reports/r.md", "content": REPORT + "See [S5].\n"})
    assert res["references"] == 2 and res["unknown_keys"] == ["S5"]
    assert "verify_citations" in res["next"]
    saved = (ws.root / "reports" / "r.md").read_text(encoding="utf-8")
    assert "Some invented title" not in saved and "## Источники" not in saved
    assert "[S1] Tianhao Wu, Yunchong Gan, Mingdong Wu (2024). *Dexterous Functional Pre-Grasp" in saved
    assert "[S2] Jun Yamada, Shaohong Zhong, Jack Collins, Ingmar Posner (2024)." in saved
    # Metadata is cached in the ledger: the second save does not look it up again.
    n = len(ws.lookups)  # type: ignore[attr-defined]
    R.save_report(ws, {"path": "reports/r.md", "content": REPORT, "overwrite": True})
    assert len(ws.lookups) == n  # type: ignore[attr-defined]


def test_verify_citations_reports_what_to_fix(ws: Workspace) -> None:
    _open(ws, "2403.12421", PAGE_S1)
    _open(ws, "2403.12861", "D-Cubed folds cloth with 75% success.")
    E.note(ws, {"source": "S1", "quote": "achieves 72.64% success over 30+ object categories"})
    E.note(ws, {"source": "S2", "quote": "D-Cubed folds cloth with 75% success."})
    R.save_report(ws, {"path": "reports/r.md", "content": REPORT})
    res = E.verify_citations(ws, {"path": "reports/r.md"})
    assert res["ok"] is False and res["cited"] == 2
    assert [(m["kind"], m["ref"]) for m in res["mismatches"]] == [("number", "S2")]
    assert '"92%"' in res["mismatches"][0]["detail"]
    assert "save_report" in res["next"]

    fixed = REPORT.replace(" and 92% on bags [S2]", "")
    R.save_report(ws, {"path": "reports/r.md", "content": fixed, "overwrite": True})
    again = E.verify_citations(ws, {"path": "reports/r.md"})
    assert again["ok"] is True and again["mismatches"] == []
    assert "error" in E.verify_citations(ws, {"path": "reports/none.md"})
    assert "error" in E.verify_citations(ws, {})

    # An answer given in chat can be checked without saving a file.
    chat = E.verify_citations(ws, {"content": "D-Cubed reaches 92% on bags [S2]."})
    assert [m["kind"] for m in chat["mismatches"]] == ["number"]
    assert "verify_citations on the corrected text" in chat["next"]


def test_verify_citations_flags_unopened_and_wrong_authors(ws: Workspace) -> None:
    _open(ws, "2403.12421", PAGE_S1)
    report = "\n".join(
        [
            "## 1. Dexterous Functional Pre-Grasp Manipulation with Diffusion Policy",
            "- **Authors:** X. Liu et al.",
            "- **Link:** [S1]",
            "",
            "Also see D-Cubed (https://arxiv.org/abs/2403.12861).",
        ]
    )
    (ws.root / "r.md").write_text(report, encoding="utf-8")
    res = E.verify_citations(ws, {"path": "r.md"})
    kinds = {(m["kind"], m["ref"]) for m in res["mismatches"]}
    assert ("authors", "S1") in kinds
    assert ("not_opened", "arxiv:2403.12861") in kinds
    assert any("Tianhao Wu" in m["detail"] for m in res["mismatches"])


def test_verify_report_file_for_the_nightly_grader(ws: Workspace) -> None:
    _open(ws, "2403.12421", PAGE_S1)
    E.note(ws, {"source": "S1", "quote": "achieves 72.64% success over 30+ object categories"})
    report = ws.root / "report.md"
    report.write_text("It reaches 72.6% [S1] and 91% [S1].\n\nSee arXiv:2403.12861.\n", encoding="utf-8")
    (ledger_dir,) = E.ledger_dirs(ws.root)
    result = E.verify_report_file(report, ledger_dir=ledger_dir, lookup=lambda refs: {})
    assert {(m.kind, m.ref) for m in result.errors} == {
        ("number", "S1"), ("not_opened", "arxiv:2403.12861")
    }
    # Without a ledger, provenance can come from the run's events.jsonl.
    fixtures = Path(__file__).parent / "fixtures" / "research" / "dexterous"
    graded = E.verify_report_file(
        fixtures / "gemma4_31b.report.md", events=fixtures / "gemma4_31b.events.jsonl"
    )
    assert {m.ref for m in graded.errors} == {"arxiv:2606.08828", "arxiv:2605.30350"}


def test_bibliography_tool(ws: Workspace) -> None:
    _open(ws, "2403.12421", PAGE_S1)
    _open(ws, "https://example.com/post", "a post", title="A Blog Post")
    res = E.bibliography(ws, {})
    assert res["count"] == 2
    assert res["markdown"].startswith("## References\n\n[S1] Tianhao Wu")
    assert "[S2] *A Blog Post*. Accessed " in res["markdown"]
    assert res["markdown"].rstrip().endswith("https://example.com/post")
    assert E.bibliography(ws, {"keys": ["S2", "S9"]})["missing"] == ["S9"]


# ── research pipeline reads from the ledger ───────────────────────────


class _Runtime:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def chat_stream(self, *, model, messages):
        self.prompts.append(messages[-1]["content"])
        yield {"type": "delta", "content": self.replies.pop(0) if self.replies else "{}"}


class _Cfg:
    class runtime:  # noqa: N801
        default_model = "m"

    models: dict[str, Any] = {}


def test_extract_facts_and_draft_section_use_the_ledger(ws: Workspace) -> None:
    rt = _Runtime(
        [
            json.dumps({"sections": [{"title": "Pre-grasp success", "questions": ["How successful?"]}]}),
            json.dumps({"facts": [{"claim": "72.64% success", "span": "achieves 72.64% success"}]}),
            "The policy reaches 72.64% success [S1].",
        ]
    )
    R.set_runtime_factory(lambda: (rt, _Cfg()))
    _open(ws, "2403.12421", PAGE_S1)
    plan = R.plan_research(ws, {"query": "pre-grasp manipulation"})
    facts = R.extract_facts(
        ws,
        {"text": PAGE_S1, "source_url": "https://arxiv.org/pdf/2403.12421",
         "report_id": plan["report_id"], "section_idx": 0},
    )
    assert facts["source"] == "S1"
    (row,) = E.EvidenceLedger.for_workspace(ws).notes()
    assert row["verbatim_quote"] == "achieves 72.64% success" and row["verified"] is True

    R.draft_section(ws, {"report_id": plan["report_id"], "section_idx": 0})
    assert '- [S1] "achieves 72.64% success" - 72.64% success' in rt.prompts[-1]
    report = R.assemble_report(ws, {"report_id": plan["report_id"]})
    assert "## References" in report["markdown"]
    assert "[S1] Tianhao Wu, Yunchong Gan, Mingdong Wu (2024)." in report["markdown"]

    unopened = R.extract_facts(ws, {"text": "x", "source_url": "https://nowhere.example"})
    assert "not opened" in unopened.get("warning", "") or unopened["count"] == 0
