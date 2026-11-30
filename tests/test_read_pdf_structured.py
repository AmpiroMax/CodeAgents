"""Markdown PDF extraction with mocked downloads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from codeagents.core.orchestrator import TOOL_RESULT_MAX_CHARS
from codeagents.core.workspace import Workspace
from codeagents.tools import pdf as pdf_mod
from codeagents.tools.pdf import read_pdf

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("pymupdf4llm")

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


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    ws = Workspace.from_path(tmp_path)
    ws.chat_id = "chat-pdf"
    return ws


@pytest.fixture
def fetched(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Record PDF downloads and supply the fixture document."""
    state: dict[str, Any] = {"downloads": []}

    def fake_download(url: str, *, timeout: int, dest: str | None = None) -> str:
        state["downloads"].append(url)
        payload = state.get("pdf")
        if payload is None:
            raise AssertionError(f"unexpected download {url}")
        Path(dest).write_bytes(payload)
        return dest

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
