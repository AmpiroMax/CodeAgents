"""read_pdf with structure: pymupdf4llm Markdown, arXiv HTML first, Europe PMC
JATS full text, the 8k default and provenance. No network."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.orchestrator import TOOL_RESULT_MAX_CHARS
from codeagents.core.workspace import Workspace
from codeagents.tools import pdf as pdf_mod
from codeagents.tools.evidence import EvidenceLedger
from codeagents.tools.pdf import read_pdf

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("pymupdf4llm")

LOREM = (
    "Dexterous hands need contact-rich control, and tactile feedback lets a policy react to slip "
    "before the object falls. We evaluate on household objects with varied shapes and masses. "
)


def make_structured_pdf(path: Path, *, extra_pages: int = 0) -> Path:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Tactile Grasping at Scale", fontsize=20)
    p1.insert_text((72, 100), "Ada Lovelace, Alan Turing", fontsize=11)
    p1.insert_text((72, 140), "Abstract", fontsize=14)
    p1.insert_text((72, 160), "We study tactile grasping. The results in prior work were limited.", fontsize=10)
    p2 = doc.new_page()
    p2.insert_text((72, 72), "1 Method", fontsize=14)
    p2.insert_text((72, 95), "We train a diffusion policy on 500 demonstrations.", fontsize=10)
    p2.insert_text((72, 140), "2 Results", fontsize=14)
    p2.insert_text((72, 160), "Our policy reaches 87% success on 20 unseen objects.", fontsize=10)
    for i in range(extra_pages):
        page = doc.new_page()
        for line in range(40):
            page.insert_text((72, 60 + line * 17), f"Appendix line {i}.{line} " + "x" * 70, fontsize=9)
    doc.set_metadata({"title": "Tactile Grasping at Scale"})
    doc.save(str(path))
    return path


def latexml_html() -> str:
    para = (LOREM * 4).strip()
    return f"""<!DOCTYPE html><html><head><title>Tactile Grasping at Scale</title></head><body>
<div class="ltx_page_main"><article class="ltx_document">
<h1 class="ltx_title ltx_title_document">Tactile Grasping at Scale</h1>
<div class="ltx_authors">
<span class="ltx_creator ltx_role_author"><span class="ltx_personname">Ada Lovelace</span></span>
<span class="ltx_creator ltx_role_author"><span class="ltx_personname">Alan Turing<br class="ltx_break">University of Manchester</span></span>
</div>
<div class="ltx_abstract"><h6 class="ltx_title ltx_title_abstract">Abstract</h6>
<p class="ltx_p">We study tactile grasping at scale. {para}</p></div>
<section class="ltx_section"><h2 class="ltx_title ltx_title_section">1 Introduction</h2>
<p class="ltx_p">{para}</p></section>
<section class="ltx_section"><h2 class="ltx_title ltx_title_section">2 Method</h2>
<p class="ltx_p">We train a diffusion policy on 500 demonstrations. {para}</p></section>
<section class="ltx_section"><h2 class="ltx_title ltx_title_section">3 Results</h2>
<p class="ltx_p">Our policy reaches 87.9% success on 5000 unseen objects. {para}</p></section>
<section class="ltx_section"><h2 class="ltx_title ltx_title_section">4 Conclusion</h2>
<p class="ltx_p">Touch matters. {para}</p></section>
</article></div></body></html>"""


JATS = """<?xml version="1.0"?>
<article><front><article-meta>
<article-id pub-id-type="pmcid">PMC1234567</article-id>
<article-id pub-id-type="doi">10.1000/JATS.1</article-id>
<title-group><article-title>Gene Editing in Mice</article-title></title-group>
<contrib-group>
<contrib contrib-type="author"><name><surname>Doe</surname><given-names>Jane</given-names></name></contrib>
<contrib contrib-type="author"><name><surname>Roe</surname><given-names>Rick</given-names></name></contrib>
</contrib-group>
<abstract><p>We edit genes in mice with high efficiency.</p></abstract>
</article-meta></front>
<body>
<sec><title>Introduction</title><p>{lorem}</p></sec>
<sec><title>Results</title><p>Editing efficiency reached 64.5% in vivo. {lorem}</p>
<sec><title>Off-target effects</title><p>No off-target edits were found in 12 loci.</p></sec></sec>
</body></article>""".replace("{lorem}", LOREM * 2)


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    ws = Workspace.from_path(tmp_path)
    ws.chat_id = "chat-pdf"
    return ws


@pytest.fixture
def fetched(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Route _fetch_text by URL; record calls; forbid PDF downloads by default."""
    state: dict[str, Any] = {"pages": {}, "calls": [], "downloads": []}

    def fake_fetch(url: str, *, timeout: int) -> str | None:
        state["calls"].append(url)
        return state["pages"].get(url)

    def fake_download(url: str, *, timeout: int, dest: str | None = None) -> str:
        state["downloads"].append(url)
        payload = state.get("pdf")
        if payload is None:
            raise AssertionError(f"unexpected download {url}")
        Path(dest).write_bytes(payload)
        return dest

    monkeypatch.setattr(pdf_mod, "_fetch_text", fake_fetch)
    monkeypatch.setattr(pdf_mod, "_download_pdf", fake_download)
    return state


# ── Markdown engine ───────────────────────────────────────────────────


def test_markdown_pages_and_find(workspace: Workspace) -> None:
    make_structured_pdf(workspace.root / "paper.pdf")
    whole = read_pdf(workspace, {"path": "paper.pdf"})
    assert whole["title"] == "Tactile Grasping at Scale"
    assert whole["text"].startswith("--- Page 1 ---\n# Tactile Grasping at Scale")
    assert "## Abstract" in whole["text"] and "# 2 Results" in whole["text"]

    res = read_pdf(workspace, {"path": "paper.pdf", "find": "Results"})
    assert res["match"] == {"find": "Results", "page": 2}
    assert res["text"].startswith("--- Page 2 ---\n# 2 Results")
    assert "500 demonstrations" not in res["text"] and "87% success" in res["text"]
    assert res["header"].startswith("Tactile Grasping at Scale Ada Lovelace")  # authors kept

    miss = read_pdf(workspace, {"path": "paper.pdf", "find": "Ablation"})
    assert "2 Results (p.2)" in miss["outline"] and "text" not in miss


def test_falls_back_to_pypdf(workspace: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "pymupdf4llm", None)  # "not installed"
    make_structured_pdf(workspace.root / "paper.pdf")
    res = read_pdf(workspace, {"path": "paper.pdf", "find": "Results"})
    assert res["text"].startswith("--- Page 2 ---\n2 Results")  # plain text, no '#'


def test_default_window_fits_the_tool_result_cap(workspace: Workspace) -> None:
    make_structured_pdf(workspace.root / "long.pdf", extra_pages=8)
    res = read_pdf(workspace, {"path": "long.pdf"})
    assert res["truncated"] is True and len(res["text"]) <= pdf_mod.DEFAULT_MAX_CHARS
    assert len(json.dumps(res, ensure_ascii=False)) < TOOL_RESULT_MAX_CHARS


def test_downloaded_pdf_caches_markdown_pages(workspace: Workspace, fetched: dict[str, Any]) -> None:
    fetched["pdf"] = make_structured_pdf(workspace.root / "src.pdf").read_bytes()
    url = "https://example.org/paper.pdf"
    read_pdf(workspace, {"url": url, "find": "Results"})
    read_pdf(workspace, {"url": url, "find": "Method"})
    assert fetched["downloads"] == [url]
    cache = workspace.root / ".codeagents" / "pdf_cache"
    (sidecar,) = cache.glob("*.md.json")
    pages = json.loads(sidecar.read_text())["pages"]
    assert "# 2 Results" in pages["2"]


# ── arXiv HTML first ──────────────────────────────────────────────────


def test_arxiv_reads_html_with_authors(workspace: Workspace, fetched: dict[str, Any]) -> None:
    fetched["pages"]["https://arxiv.org/html/2501.00001"] = latexml_html()
    res = read_pdf(workspace, {"url": "arxiv.org/abs/2501.00001", "find": "Results"})
    assert res["source"] == "https://arxiv.org/html/2501.00001" and res["format"] == "html"
    assert res["title"] == "Tactile Grasping at Scale"
    assert res["authors"] == ["Ada Lovelace", "Alan Turing"]
    assert "header" not in res
    assert "## 3 Results" in res["text"].split("\n", 2)[1]
    assert res["text"].startswith("--- Part ")
    assert "87.9% success" in res["text"]
    assert res["cite_as"] == "S1"
    assert fetched["downloads"] == []

    method = read_pdf(workspace, {"url": "https://arxiv.org/pdf/2501.00001", "find": "Method"})
    assert method["cite_as"] == "S1"  # same paper, same key
    assert "500 demonstrations" in method["text"]
    assert fetched["calls"].count("https://arxiv.org/html/2501.00001") == 1  # cached

    miss = read_pdf(workspace, {"url": "2501.00001", "find": "Ablation"})
    assert any(o.startswith("3 Results (part ") for o in miss["outline"])

    ledger = EvidenceLedger.for_workspace(workspace)
    src = ledger.sources()["S1"]
    assert src["arxiv_id"] == "2501.00001" and src["authors"] == ["Ada Lovelace", "Alan Turing"]
    assert "87.9% success" in ledger.seen_text("S1")


def test_arxiv_without_html_uses_the_pdf(workspace: Workspace, fetched: dict[str, Any]) -> None:
    fetched["pdf"] = make_structured_pdf(workspace.root / "src.pdf").read_bytes()
    res = read_pdf(workspace, {"url": "2501.00002", "find": "Results"})
    assert res["source"] == "https://arxiv.org/pdf/2501.00002" and "format" not in res
    assert "87% success" in res["text"] and res["cite_as"] == "S1"
    read_pdf(workspace, {"url": "2501.00002", "find": "Method"})
    # The HTML miss is remembered: arXiv is asked once, the PDF downloaded once.
    assert fetched["calls"] == ["https://arxiv.org/html/2501.00002"]
    assert fetched["downloads"] == ["https://arxiv.org/pdf/2501.00002"]
    assert EvidenceLedger.for_workspace(workspace).sources()["S1"]["arxiv_id"] == "2501.00002"


# ── Europe PMC ────────────────────────────────────────────────────────


def test_pmc_reads_jats_full_text(workspace: Workspace, fetched: dict[str, Any]) -> None:
    fetched["pages"][pdf_mod.EUROPEPMC_FULLTEXT_URL.format(pmcid="PMC1234567")] = JATS
    res = read_pdf(workspace, {"url": "https://europepmc.org/article/PMC/PMC1234567", "find": "Results"})
    assert res["format"] == "jats" and res["title"] == "Gene Editing in Mice"
    assert res["authors"] == ["Jane Doe", "Rick Roe"]
    assert "64.5% in vivo" in res["text"] and "### Off-target effects" in res["text"]
    assert res["source"] == "https://europepmc.org/article/PMC/PMC1234567"
    src = EvidenceLedger.for_workspace(workspace).sources()[res["cite_as"]]
    assert src["doi"] == "10.1000/jats.1"
    missing = read_pdf(workspace, {"url": "PMC7654321"})
    assert "no open-access full text" in missing["error"]


# ── helpers ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("heading", ["VI. EXPERIMENTAL RESULTS", "VI. EXPERIMENTALRESULTS", "4 Main Results"])
def test_find_prefers_a_heading_containing_the_word(heading: str) -> None:
    pages = [
        (1, "Abstract\nExperimental results and controlled ablations show that touch helps."),
        (4, f"{heading}\nWe report success rates."),
    ]
    assert pdf_mod._find_position(pages, "Results") == (4, 0)
    md = "Intro text with results mentioned.\n\n# VI. EXPERIMENTAL RESULTS\n\nNumbers."
    assert md[pdf_mod._markdown_offset(md, "Results") :].startswith("# VI. EXPERIMENTAL RESULTS")


def test_split_parts_starts_parts_at_sections() -> None:
    md = "# T\n\nIntro.\n\n## 1 A\n\n" + "a " * 300 + "\n\n## 2 B\n\n" + ("b " * 400 + "\n\n") * 6
    parts = pdf_mod.split_parts(md, size=1000)
    assert parts[0].startswith("# T") and any(p.startswith("## 2 B") for p in parts)
    assert all(len(p) <= 1500 for p in parts)


@pytest.mark.parametrize(
    "raw, arxiv, pmcid",
    [
        ("2501.00001", "2501.00001", None),
        ("https://arxiv.org/abs/2501.00001v2", "2501.00001v2", None),
        ("PMC1234567", None, "PMC1234567"),
        ("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1234567/", None, "PMC1234567"),
        ("https://example.org/a.pdf", None, None),
    ],
)
def test_source_kinds(raw: str, arxiv: str | None, pmcid: str | None) -> None:
    assert pdf_mod.arxiv_id_of(raw) == arxiv
    assert pdf_mod.pmcid_of(raw) == pmcid
