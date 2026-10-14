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


# ── 4-6. numbers: ranges, signs, rounding, non-claims ─────────────────


def _report_numbers(text: str) -> list[tuple[str, float]]:
    blanked = C._blank(text, C._line_occurrences(text))
    return [(n.raw, n.value) for n in C.extract_numbers(blanked, for_report=True)]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("success rose 30-50% [S1]", [("30", 30.0), ("50%", 50.0)]),
        ("a 2-3x speedup over 12 baselines [S1]", [("3x", 3.0), ("12", 12.0)]),
        ("scores of 85.1/90.2 on the two splits [S1]", [("85.1", 85.1), ("90.2", 90.2)]),
        ("accuracy changed by -3.2% [S1]", [("-3.2%", -3.2)]),
        ("accuracy changed by −3.2% [S1]", [("−3.2%", -3.2)]),
        ("gains of 12–15% [S1]", [("12", 12.0), ("15%", 15.0)]),
    ],
)
def test_number_ranges_and_signs_are_extracted(text: str, expected: list[tuple[str, float]]) -> None:
    assert _report_numbers(text) == expected


def test_number_lookbehind_still_skips_names_and_dates() -> None:
    assert _report_numbers("GPT-4 and top-5 accuracy on Llama-3-70B [S1]") == []
    assert _report_numbers("released on 2024-03-12 [S1]") == []
    assert _report_numbers("see pp. 12-20 and Table 11-12 [S1]") == []


@pytest.mark.parametrize("source, cited", [(86.5, "87"), (0.125, "0.13"), (72.5, "73"), (72.64, "72.6")])
def test_rounding_half_up_is_accepted(source: float, cited: str) -> None:
    decimals = len(str(source).split(".")[1])
    cand = [C.Number(str(source), source, decimals)]
    assert C.number_supported(C.extract_numbers(cited)[0], cand)
    assert not C.number_supported(C.extract_numbers("88")[0], [C.Number("86.5", 86.5, 1)])


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Llama 3.1 and Qwen 2.5 reach 87.9% [S1].", [("87.9%", 87.9)]),
        ("Version 2.0 of the dataset has 400 clips [S1]", [("400", 400.0)]),
        ("Published on 12 March 2024, it reaches 88% [S2].", [("88%", 88.0)]),
        ("Since March 12, it reaches 88% [S2].", [("88%", 88.0)]),
        ("Опубликовано 12 марта 2024, точность 88% [S2].", [("88%", 88.0)]),
        ("as reported in [12] and [S1], 85%", [("85%", 85.0)]),
        ("prior work [12, 14] and [S1] reach 85%", [("85%", 85.0)]),
        ("Among 30 tasks, 12 succeeded [S1]", [("30", 30.0), ("12", 12.0)]),
    ],
)
def test_versions_dates_and_reference_markers_are_not_claims(
    text: str, expected: list[tuple[str, float]]
) -> None:
    assert _report_numbers(text) == expected


# ── 7. DOIs and URLs with balanced parentheses ────────────────────────


@pytest.mark.parametrize(
    "line, idents",
    [
        ("See https://doi.org/10.1016/S0140-6736(20)30183-5 [S1]",
         ["doi:10.1016/s0140-6736(20)30183-5", "S1"]),
        ("doi:10.1016/S0092-8674(00)81683-9.", ["doi:10.1016/s0092-8674(00)81683-9"]),
        ("(doi:10.1016/S0092-8674(00)81683-9)", ["doi:10.1016/s0092-8674(00)81683-9"]),
        ("[Transformer](https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture))",
         ["url:en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)"]),
        ("(see https://example.com/a)", ["url:example.com/a"]),
    ],
)
def test_identifiers_keep_balanced_parentheses(line: str, idents: list[str]) -> None:
    assert [o.ident for o in C._line_occurrences(line)] == idents


def test_parenthesised_doi_and_wiki_url_are_not_reported_unopened() -> None:
    report = (
        "# Review\n\n"
        "Smith et al. (doi:10.1016/S0140-6736(20)30183-5) describe the outbreak.\n"
        "See also https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture) for background.\n"
    )
    opened = [
        "https://doi.org/10.1016/S0140-6736(20)30183-5",
        "https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)",
    ]
    res = C.verify_report(report, opened=opened)
    assert res.ok and not res.mismatches
    assert C.identity("https://doi.org/10.1000/ABC(2)") == "doi:10.1000/abc(2)"
    assert C.identity("doi:10.1000/abc).") == "doi:10.1000/abc"


# ── 8. card headings: bylines and section titles ──────────────────────

DEXUMI_META = {
    "title": "DexUMI: Using Human Hand as the Universal Manipulation Interface for Dexterous Manipulation",
    "authors": ["Mengda Xu", "Han Zhang", "Yifan Hou"],
    "year": 2025,
}
DEXUMI_SOURCES = {"S1": {"key": "S1", "url": "https://arxiv.org/abs/2505.21864", "arxiv_id": "2505.21864",
                         "opened": True, "meta": DEXUMI_META}}


@pytest.mark.parametrize(
    "heading",
    [
        "### DexUMI (Xu et al., 2025) [S1]",
        "### 2.1 DexUMI — Xu et al. (2025) [S1]",
        "### DexUMI (Xu and Zhang, 2025) [S1]",
        "## Data collection [S1]",
        "### DexUMI [S1]",
    ],
)
def test_card_headings_do_not_raise_id_mismatch(heading: str) -> None:
    res = C.verify_report(f"# R\n\n{heading}\n\nIt uses an exoskeleton.\n",
                          sources=DEXUMI_SOURCES, notes=[], lookup=lambda refs: {})
    assert res.ok, res.to_dict()
    assert "id_mismatch" not in {m.kind for m in res.mismatches}


def test_heading_byline_is_stripped_and_year_kept() -> None:
    assert C._clean_heading("DexUMI (Xu et al., 2025)") == ("DexUMI", 2025)
    assert C._clean_heading("2.1 DexUMI — Xu et al. (2025)") == ("DexUMI", 2025)
    assert C._clean_heading("Perception, Planning and Control (2024)") == (
        "Perception, Planning and Control", 2024
    )
    # A heading that names a different paper is still worth a warning.
    res = C.verify_report("# R\n\n## Gene editing in mice [S1]\n\nText.\n",
                          sources=DEXUMI_SOURCES, notes=[], lookup=lambda refs: {})
    assert res.ok and "heading_mismatch" in {m.kind for m in res.warnings}
    # A title given in a Title: line keeps the id_mismatch error.
    card = "# R\n\n## Paper [S1]\n\n- **Title:** Gene editing in mice\n"
    res = C.verify_report(card, sources=DEXUMI_SOURCES, notes=[], lookup=lambda refs: {})
    assert ("id_mismatch", "S1") in {(m.kind, m.ref) for m in res.errors}


# ── 9. arXiv HTML: every author, not just the first ───────────────────

_BODY = "<p>" + ("Body text of the paper. " * 200) + "</p></article></div></body></html>"


def test_arxiv_html_reads_all_authors_past_nested_notes() -> None:
    from codeagents.tools import pdf

    html = (
        '<html><head><title>DexUMI</title></head><body><div class="ltx_page_main">'
        '<article class="ltx_document"><h1 class="ltx_title ltx_title_document">DexUMI: Using '
        "Human Hand as the Universal Manipulation Interface</h1>"
        '<div class="ltx_authors"><span class="ltx_creator ltx_role_author">'
        '<span class="ltx_personname">Mengda Xu<span class="ltx_note ltx_role_thanks">'
        '<sup class="ltx_note_mark">*</sup><span class="ltx_note_outer"><span class="ltx_note_content">'
        '<sup class="ltx_note_mark">*</sup>Equal contribution</span></span></span>, Han Zhang'
        '<sup class="ltx_sup">1</sup>, Yifan Hou<sup class="ltx_sup">2</sup>\n</span></span>'
        '<span class="ltx_creator ltx_role_author"><span class="ltx_personname">Shuran Song'
        '<br class="ltx_break"/>Stanford University</span>'
        '<span class="ltx_author_notes">Corresponding author</span></span></div>' + _BODY
    )
    doc = pdf._arxiv_html_doc(html)
    assert doc is not None
    assert doc.authors == ["Mengda Xu", "Han Zhang", "Yifan Hou", "Shuran Song"]


# ── 10. transient HTTP errors are not cached as "no HTML version" ─────


@pytest.mark.parametrize("status, missing", [(404, True), (410, True), (429, False), (503, False)])
def test_fetch_text_only_treats_404_and_410_as_missing(
    monkeypatch: pytest.MonkeyPatch, status: int, missing: bool
) -> None:
    import httpx

    from codeagents.tools import pdf

    real_client = httpx.Client

    def client(**kwargs: Any) -> httpx.Client:
        return real_client(transport=httpx.MockTransport(lambda req: httpx.Response(status)), **kwargs)

    monkeypatch.setattr(httpx, "Client", client)
    if missing:
        assert pdf._fetch_text("https://arxiv.org/html/2501.00001", timeout=5) is None
    else:
        with pytest.raises(Exception, match=str(status)):
            pdf._fetch_text("https://arxiv.org/html/2501.00001", timeout=5)


def test_transient_failure_is_retried_next_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from codeagents.tools import pdf

    workspace = Workspace.from_path(tmp_path)
    calls: list[str] = []
    answers: list[Any] = [RuntimeError("HTTP 503 from arxiv.org"), None, "never asked"]

    def fake_fetch(url: str, *, timeout: int) -> str | None:
        calls.append(url)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(pdf, "_fetch_text", fake_fetch)
    url = "https://arxiv.org/html/2501.00001"
    assert pdf._cached_parts_doc(workspace, url, pdf._arxiv_html_doc, timeout=5) is None
    assert pdf._cached_parts_doc(workspace, url, pdf._arxiv_html_doc, timeout=5) is None  # asked again
    assert pdf._cached_parts_doc(workspace, url, pdf._arxiv_html_doc, timeout=5) is None  # 404 cached
    assert len(calls) == 2


# ── 11. every References section is replaced ──────────────────────────


def test_replace_references_drops_every_reference_section() -> None:
    text = (
        "# R\n\nBody [S1].\n\n## References\n\n- old ref 1\n\n## Appendix\n\nstuff\n\n"
        "## Sources\n\n- more old refs\n"
    )
    out = C.replace_references(text, "## References\n\n[S1] new")
    assert "old ref" not in out
    assert out == "# R\n\nBody [S1].\n\n## Appendix\n\nstuff\n\n## References\n\n[S1] new\n"


# ── 12. a page opened by its DOI keeps the DOI ────────────────────────


def test_doi_url_records_the_doi(ws: Workspace) -> None:
    led = E.EvidenceLedger.for_workspace(ws)
    key = led.record_open(url="https://doi.org/10.1145/3292500.3330701", via="web_fetch",
                          title="KDD paper", text="x" * 100)
    src = led.sources()[key]
    assert src["doi"] == "10.1145/3292500.3330701" and src["kind"] == "paper"
    # The DOI alone now resolves to the same source.
    assert led.resolve("10.1145/3292500.3330701") == key
    assert led.record_open(url="doi:10.1145/3292500.3330701", via="read_pdf") == key


# ── 14. opened_from_events accepts parsed rows ────────────────────────


def test_opened_from_events_accepts_parsed_rows() -> None:
    rows = [
        {"type": "tool_call", "name": "read_pdf", "arguments": {"url": "2401.12345"}},
        {"type": "tool_result", "name": "read_pdf", "result": {"text": "ok", "source": "2401.12345"}},
        {"type": "tool_call", "name": "web_fetch", "arguments": '{"url": "https://a.org/x"}'},
        {"type": "tool_result", "name": "web_fetch", "result": '["x"]'},
        {"type": "tool_call", "name": "web_fetch", "arguments": {"url": "https://b.org/y"}},
        {"type": "tool_result", "name": "web_fetch", "result": {"error": "404"}},
        {"type": "tool_call", "name": "read_pdf", "arguments": None},
        {"type": "tool_result", "name": "read_pdf", "result": 42},
    ]
    assert C.opened_from_events(rows) == {"arxiv:2401.12345", "url:a.org/x"}


# ── 15. PubMed-style author names ─────────────────────────────────────


@pytest.mark.parametrize(
    "raw, people",
    [
        ("Smith AB, Jones CD and Lee EF", ["A. B. Smith", "C. D. Jones", "E. F. Lee"]),
        ("Smith AB, Jones CD", ["A. B. Smith", "C. D. Jones"]),
        ("Garcia Lopez M, Doe J", ["M. Garcia Lopez", "J. Doe"]),
        ("Liu, XY; Chen, Y.", ["X. Y. Liu", "Y. Chen"]),
        ("Smith III, Jones CD", ["Smith III", "C. D. Jones"]),
        ("UC Berkeley, CMU", []),
        ("Stanford AI Lab, Toyota TRI", []),
    ],
)
def test_pubmed_initials_are_people_not_institutions(raw: str, people: list[str]) -> None:
    assert C.parse_author_names(raw)[0] == people


def test_pubmed_style_reference_matches_the_real_authors() -> None:
    actual = ["Alice B. Smith", "Carl D. Jones", "Eve F. Lee"]
    assert C.compare_authors("Smith AB, Jones CD, Lee EF", actual) is None
    assert C.compare_authors("Smith AB, Jones CD", ["Tianhao Wu", "Hao Dong"])[0] == "authors"
    report = (
        "# R\n\nSmith AB, Jones CD and Lee EF found a 40% improvement [S2].\n\n## References\n\n"
        '[S2] Smith AB, Jones CD, Lee EF (2020). "A study of things in the world". '
        "doi:10.1016/S0140-6736(20)30183-5\n"
    )
    sources = {"S2": {"key": "S2", "url": "https://doi.org/10.1016/S0140-6736(20)30183-5",
                      "doi": "10.1016/s0140-6736(20)30183-5", "opened": True}}
    meta = {"title": "A study of things in the world", "authors": actual, "year": 2020}
    res = C.verify_report(report, sources=sources, lookup=lambda refs: {r["ref"]: meta for r in refs})
    assert res.ok and not res.mismatches, res.to_dict()


def test_europepmc_builds_names_from_first_and_last_name() -> None:
    from codeagents.tools import papers

    item = {
        "title": "Gene editing in mice.",
        "authorList": {"author": [
            {"fullName": "Smith AB", "firstName": "Alice B", "lastName": "Smith", "initials": "AB"},
            {"fullName": "Jones CD", "lastName": "Jones", "initials": "CD"},
            {"collectiveName": "The Mouse Consortium"},
        ]},
    }
    assert papers._europepmc_work(item)["authors"] == ["Alice B Smith", "C. D. Jones",
                                                       "The Mouse Consortium"]
    fallback = papers._europepmc_work({"title": "T", "authorString": "Doe J, Roe RA."})
    assert fallback["authors"] == ["J. Doe", "R. A. Roe"]


# ── 16. a bare number is an arXiv id only where it can be one ─────────


def test_bare_numbers_are_not_arxiv_ids_without_context() -> None:
    line = "The loss fell to 1203.5000 after 2310.12345 steps [S1]."
    assert [o.ident for o in C._line_occurrences(line)] == ["S1"]
    assert _report_numbers(line) == [("1203.5000", 1203.5), ("2310.12345", 2310.12345)]
    assert C.parse_report(f"# R\n\n{line}\n").refs == ["S1"]


@pytest.mark.parametrize(
    "line",
    [
        "Built on arXiv:2310.12345.",
        "See https://arxiv.org/abs/2310.12345v2.",
        "- **arXiv:** 2310.12345",
        "- Link: 2310.12345",
        "[S3] Smith et al. A study of things. 2310.12345",
        "[2310.12345](https://huggingface.co/papers/2310.12345)",
    ],
)
def test_bare_ids_in_an_id_position_are_arxiv_ids(line: str) -> None:
    assert "arxiv:2310.12345" in [o.ident for o in C._line_occurrences(line)]


def test_bare_id_counts_when_the_report_cites_it_elsewhere_or_in_references() -> None:
    report = (
        "# R\n\n## Paper A\n\n- **Link:** https://arxiv.org/abs/2403.12421\n\n"
        "## Discussion\n\nBoth 2403.12421 and 1203.5000 show gains.\n\n"
        "## References\n\n- Lee et al. Another paper. 2405.01234\n"
    )
    parsed = C.parse_report(report)
    assert parsed.refs == ["arxiv:2403.12421", "arxiv:2405.01234"]
    assert parsed.lines_of["arxiv:2403.12421"] == [5, 9]


# ── 17. comma lists and space-grouped thousands ───────────────────────


@pytest.mark.parametrize(
    "text, expected",
    [
        ("we sweep k = 1,2,4,8 and 16,32,64 [S1]", [("16", 16.0), ("32", 32.0), ("64", 64.0)]),
        ("n = 1 024 tokens [S1]", [("1 024", 1024.0)]),
        ("a 10 000-sample set [S1]", [("10 000", 10000.0)]),
        ("рост в 1,5 раза [S1]", [("1,5", 1.5)]),
        ("1,234,567 rows [S1]", [("1,234,567", 1234567.0)]),
    ],
)
def test_comma_lists_and_space_thousands(text: str, expected: list[tuple[str, float]]) -> None:
    assert _report_numbers(text) == expected


def test_a_comma_list_is_integers_not_a_decimal() -> None:
    assert [n.value for n in C.extract_numbers("k = 1,2,4,8")] == [1.0, 2.0, 4.0, 8.0]
