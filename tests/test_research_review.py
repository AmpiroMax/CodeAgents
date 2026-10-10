"""Regression tests for the independent review of the research tools
(citations, evidence ledger, read_pdf, paper metadata). One test per
finding; the reviewer's repro scripts t1-t7 are folded in here."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.workspace import Workspace
from codeagents.tools import citations as C
from codeagents.tools import evidence as E


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    monkeypatch.setattr(E, "_lookup", lambda refs, workspace: {})
    w = Workspace.from_path(tmp_path)
    w.chat_id = "chat1"
    return w


# ── 1. an empty ledger must not pass made-up keys ─────────────────────


def test_empty_ledger_flags_unknown_keys_and_unopened_ids(ws: Workspace) -> None:
    report = (
        "DexUMI is a hand exoskeleton [S1]. Another approach uses tactile gloves [S7] "
        "(arXiv:2303.04137).\n"
    )
    res = C.verify_report(report, sources={}, notes=[], lookup=None)
    kinds = {(m.kind, m.ref) for m in res.errors}
    assert kinds == {("unknown_key", "S1"), ("unknown_key", "S7"), ("not_opened", "arxiv:2303.04137")}
    assert not res.ok

    tool = E.verify_citations(ws, {"content": report})
    assert tool["ok"] is False
    assert {(m["kind"], m["ref"]) for m in tool["mismatches"] if m["severity"] == "error"} == kinds
    # No ledger at all (sources=None) still skips provenance, as before.
    assert C.verify_report(report).ok


# ── 2. numbers from flagged quotes are not evidence ───────────────────


def test_numbers_from_unverified_quotes_do_not_count(ws: Workspace) -> None:
    led = E.EvidenceLedger.for_workspace(ws)
    key = led.record_open(
        url="https://example.com/a", via="web_fetch", title="A page",
        text="Intro text. The method reaches 72% success on the benchmark with 12 objects.",
    )
    flagged = E.note(ws, {"source": key, "quote": "Completely different sentence claiming 55% "
                                                  "accuracy on ImageNet."})
    assert flagged["not_in_source"]
    res = E.verify_citations(ws, {"content": f"It reaches 55% accuracy [{key}]."})
    assert res["ok"] is False
    (bad,) = [m for m in res["mismatches"] if m["severity"] == "error"]
    assert bad["ref"] == key and "not found in the text" in bad["detail"]

    # A verified quote for the same source still backs its numbers.
    E.note(ws, {"source": key, "quote": "The method reaches 72% success on the benchmark"})
    ok = E.verify_citations(ws, {"content": f"It reaches 72% success [{key}]."})
    assert ok["ok"] is True
    mixed = E.verify_citations(ws, {"content": f"It reaches 72% success and 55% accuracy [{key}]."})
    assert [m["detail"].split('"')[1] for m in mixed["mismatches"]] == ["55%"]
    assert "not found in the text" in mixed["mismatches"][0]["detail"]


# ── 3. a near-verbatim quote must keep the source's numbers ──────────


def test_fuzzy_quote_match_rejects_changed_numbers(ws: Workspace) -> None:
    led = E.EvidenceLedger.for_workspace(ws)
    key = led.record_open(
        url="https://example.com/a", via="web_fetch", title="A page",
        text="Intro text. The method reaches 72% success on the benchmark with 12 objects. "
             "More text follows here.",
    )
    assert led.quote_found(key, "The method reaches 99% success on the benchmark.") is False
    assert led.quote_found(
        key, "The method reaches 72.0% success on the benchmark with 120 objects."
    ) is False
    assert led.quote_found(key, "Our approach reaches 95% success on the benchmark.") is False
    # OCR-style noise with the same numbers still matches.
    assert led.quote_found(key, "The rnethod reaches 72% success on the benchmark with 12 objects.")
    assert led.quote_found(key, "The method reaches 72.0% success on the benchmark with 12 objects.")
