"""read_pdf: arXiv source normalisation, compact output, find windowing,
download cap and caching. PDFs are generated in-test; no network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from codeagents.core.workspace import Workspace
from codeagents.tools import pdf as pdf_mod
from codeagents.tools.pdf import normalize_pdf_source, read_pdf


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(pages: list[list[str]], *, title: str | None = None) -> bytes:
    """Build a minimal text PDF (Helvetica, one line per entry)."""
    objects: list[bytes] = []
    n = len(pages)
    page_ids = [4 + 2 * i for i in range(n)]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for lines in pages:
        content_id = len(objects) + 2
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        ops = ["BT", "/F1 11 Tf", "72 740 Td", "14 TL"]
        for line in lines:
            ops.append(f"({_escape(line)}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )
    info_id = None
    if title:
        objects.append(f"<< /Title ({_escape(title)}) >>".encode())
        info_id = len(objects)
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    trailer = f"<< /Size {len(objects) + 1} /Root 1 0 R"
    if info_id:
        trailer += f" /Info {info_id} 0 R"
    out += f"trailer\n{trailer} >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


PAPER_PAGES = [
    [
        "Learning Dexterous Grasping with Tactile Feedback",
        "Ada Lovelace, Alan Turing",
        "Abstract",
        "We present a tactile policy for dexterous grasping.",
        "1 Introduction",
        "Dexterous hands are hard to control. The results in prior work",
        "were limited to simulation.",
    ],
    [
        "2 Method",
        "We train a diffusion policy on 500 demonstrations.",
        "3 Results",
        "Our policy reaches 87% success on 20 unseen objects.",
    ],
    [
        "4 Conclusion",
        "Tactile sensing improves grasp success by 25 points.",
        "References",
        "[1] Someone. A paper. 2020.",
    ],
]


@pytest.fixture(autouse=True)
def pypdf_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests pin the pypdf plain-text path (exact line layout); the
    Markdown engine and arXiv HTML are covered in test_read_pdf_structured."""
    monkeypatch.setattr(pdf_mod, "PDF_ENGINE", "pypdf")
    monkeypatch.setattr(pdf_mod, "_fetch_text", lambda url, *, timeout: None)


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace.from_path(tmp_path)


@pytest.fixture
def paper(tmp_path: Path) -> Path:
    path = tmp_path / "paper.pdf"
    path.write_bytes(make_pdf(PAPER_PAGES))
    return path


# ── normalisation ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2401.12345", "https://arxiv.org/pdf/2401.12345"),
        ("2401.12345v2", "https://arxiv.org/pdf/2401.12345v2"),
        ("arXiv:2401.12345", "https://arxiv.org/pdf/2401.12345"),
        ("hep-th/9901001", "https://arxiv.org/pdf/hep-th/9901001"),
        ("https://arxiv.org/abs/2401.12345", "https://arxiv.org/pdf/2401.12345"),
        ("http://arxiv.org/abs/2401.12345v3", "https://arxiv.org/pdf/2401.12345v3"),
        ("arxiv.org/abs/2401.12345", "https://arxiv.org/pdf/2401.12345"),
        ("https://www.arxiv.org/pdf/2401.12345.pdf", "https://arxiv.org/pdf/2401.12345"),
        ("https://arxiv.org/html/2401.12345v1", "https://arxiv.org/pdf/2401.12345v1"),
        ("https://example.com/paper.pdf", "https://example.com/paper.pdf"),
        ("papers/local.pdf", "papers/local.pdf"),
    ],
)
def test_normalize_pdf_source(raw: str, expected: str) -> None:
    assert normalize_pdf_source(raw) == expected


def test_arxiv_id_is_downloaded_from_pdf_url(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    payload = make_pdf(PAPER_PAGES)

    def fake_download(url: str, *, timeout: int, dest: str | None = None) -> str:
        seen.append(url)
        Path(dest).write_bytes(payload)
        return dest

    monkeypatch.setattr(pdf_mod, "_download_pdf", fake_download)
    first = read_pdf(workspace, {"url": "2401.12345", "find": "Results"})
    second = read_pdf(workspace, {"path": "arxiv.org/abs/2401.12345", "find": "Conclusion"})

    assert seen == ["https://arxiv.org/pdf/2401.12345"]  # second call hits the cache
    assert first["source"] == "https://arxiv.org/pdf/2401.12345"
    assert first["match"]["page"] == 2
    assert second["match"]["page"] == 3
    cache = workspace.root / ".codeagents" / "pdf_cache"
    assert len(list(cache.glob("*.pdf"))) == 1
    assert len(list(cache.glob("*.pages.json"))) == 1


# ── compact output ────────────────────────────────────────────────────


def test_read_pdf_compact_shape(workspace: Workspace, paper: Path) -> None:
    res = read_pdf(workspace, {"path": "paper.pdf"})
    assert set(res) == {"source", "title", "n_pages", "pages_read", "text", "truncated", "cite_as"}
    assert res["cite_as"] == "S1"
    assert read_pdf(workspace, {"path": "paper.pdf", "find": "Results"})["cite_as"] == "S1"
    assert res["n_pages"] == 3
    assert res["pages_read"] == "1-3"
    assert res["truncated"] is False
    assert res["title"] == "Learning Dexterous Grasping with Tactile Feedback"
    assert res["text"].startswith("--- Page 1 ---\n")
    assert "--- Page 3 ---" in res["text"]
    assert "87% success" in res["text"]


def test_read_pdf_prefers_metadata_title(workspace: Workspace, tmp_path: Path) -> None:
    (tmp_path / "t.pdf").write_bytes(make_pdf(PAPER_PAGES, title="Tactile Dexterity Paper"))
    assert read_pdf(workspace, {"path": "t.pdf"})["title"] == "Tactile Dexterity Paper"


def test_read_pdf_max_chars_truncates_with_next_hint(workspace: Workspace, paper: Path) -> None:
    res = read_pdf(workspace, {"path": "paper.pdf", "max_chars": 500})
    assert len(res["text"]) <= 500
    assert res["truncated"] is True
    assert "page_start=" in res["next"]


def test_read_pdf_page_range(workspace: Workspace, paper: Path) -> None:
    res = read_pdf(workspace, {"path": "paper.pdf", "page_start": 2, "page_end": 2})
    assert res["pages_read"] == "2"
    assert res["text"].startswith("--- Page 2 ---")
    assert "--- Page 3 ---" not in res["text"]


# ── find windowing ────────────────────────────────────────────────────


def test_find_jumps_to_section_heading_not_earlier_mention(
    workspace: Workspace, paper: Path
) -> None:
    # "results" also occurs on page 1 in running text; the heading wins.
    res = read_pdf(workspace, {"path": "paper.pdf", "find": "Results"})
    assert res["match"] == {"find": "Results", "page": 2}
    assert res["text"].startswith("--- Page 2 ---\n3 Results")
    assert "We train a diffusion policy" not in res["text"]  # window starts at the match
    assert "Conclusion" in res["text"]  # and continues onto later pages
    assert res["pages_read"] == "2-3"


def test_find_handles_plural_and_small_window(workspace: Workspace, paper: Path) -> None:
    # The heading is "4 Conclusion"; the plural query still lands on it.
    res = read_pdf(workspace, {"path": "paper.pdf", "find": "Conclusions", "max_chars": 500})
    assert res["match"]["page"] == 3
    assert res["text"].startswith("--- Page 3 ---\n4 Conclusion")
    assert len(res["text"]) <= 500


def test_find_falls_back_to_plain_occurrence(workspace: Workspace, paper: Path) -> None:
    res = read_pdf(workspace, {"path": "paper.pdf", "find": "500 demonstrations"})
    assert res["match"]["page"] == 2
    assert res["text"].startswith("--- Page 2 ---\nWe train a diffusion policy")


def test_find_miss_returns_outline(workspace: Workspace, paper: Path) -> None:
    res = read_pdf(workspace, {"path": "paper.pdf", "find": "Ablation"})
    assert "not found" in res["error"]
    assert "3 Results (p.2)" in res["outline"]
    assert "Abstract (p.1)" in res["outline"]
    assert "text" not in res


def test_tidy_ligatures_and_line_break_hyphens() -> None:
    assert pdf_mod._tidy("ﬁve-ﬁngered high-\ndimensional  hands\n\n\n\nx") == (
        "five-fingered high-dimensional hands\n\nx"
    )


def test_ieee_small_caps_headings_and_wrapped_title() -> None:
    # Real pypdf output of IEEE papers splits small-caps headings.
    pages = [
        (1, "Learning Complex Dexterous Manipulation with\nDeep Reinforcement Learning\n"
            "Aravind Rajeswaran1, Vikash Kumar 2\nI. I NTRODUCTION\nText."),
        (6, "V. R ESULTS AND DISCUSSION\nOur results.\nA. Reinforcement Learning from Scratch"),
        (8, "VI. C ONCLUSION\nDone.\nREFERENCES\n[1] A. Smith, B. Jones. Paper."),
    ]
    assert pdf_mod._find_position(pages, "Results") == (6, 0)
    assert pdf_mod._find_position(pages, "Conclusion") == (8, 0)
    assert pdf_mod._outline(pages) == [
        "I. INTRODUCTION (p.1)",
        "V. RESULTS AND DISCUSSION (p.6)",
        "A. Reinforcement Learning from Scratch (p.6)",
        "VI. CONCLUSION (p.8)",
        "REFERENCES (p.8)",
    ]
    assert pdf_mod._guess_title({}, pages[0][1]) == (
        "Learning Complex Dexterous Manipulation with Deep Reinforcement Learning"
    )


def test_heading_detection_rejects_body_lines() -> None:
    assert pdf_mod._is_heading_for("4 Results", "results")
    assert pdf_mod._is_heading_for("IV. RESULTS AND DISCUSSION", "results")
    assert pdf_mod._is_heading_for("Conclusions and Future Work", "conclusion")
    assert pdf_mod._is_heading_for("Abstract—We present a method", "abstract")
    assert not pdf_mod._is_heading_for("Results show that our method works", "results")
    assert not pdf_mod._is_heading_for("results were limited to simulation", "results")
    assert not pdf_mod._is_heading_for("Resultant forces", "result")


# ── errors / limits ───────────────────────────────────────────────────


def test_not_a_pdf(workspace: Workspace, tmp_path: Path) -> None:
    (tmp_path / "fake.pdf").write_text("<html>nope</html>")
    res = read_pdf(workspace, {"path": "fake.pdf"})
    assert res["error"] == "not a PDF (bad signature)"


def test_missing_file(workspace: Workspace) -> None:
    assert "file not found" in read_pdf(workspace, {"path": "nope.pdf"})["error"]


def test_download_cap_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    big = b"%PDF-1.4\n" + b"0" * 4096

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=big)

    real_client = httpx.Client

    def fake_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", fake_client)
    monkeypatch.setattr(pdf_mod, "MAX_DOWNLOAD_BYTES", 1024)
    with pytest.raises(ValueError, match="too large|download cap"):
        pdf_mod._download_pdf("https://example.com/big.pdf", timeout=5, dest=str(tmp_path / "x.pdf"))
    assert not (tmp_path / "x.pdf").exists()
    assert not list(tmp_path.glob("*.part"))

    monkeypatch.setattr(pdf_mod, "MAX_DOWNLOAD_BYTES", 10_000)
    path = pdf_mod._download_pdf("https://example.com/ok.pdf", timeout=5, dest=str(tmp_path / "x.pdf"))
    assert Path(path).read_bytes() == big


def test_find_early_heading_leaves_later_pages_unread(workspace: Workspace, monkeypatch) -> None:
    from pypdf._page import PageObject

    pages = [["Results", "result " * 120]] + [["Appendix"]] * 40
    (workspace.root / "long.pdf").write_bytes(make_pdf(pages))
    extracted = []
    extract_text = PageObject.extract_text

    def record(page, *args, **kwargs):
        extracted.append(page)
        return extract_text(page, *args, **kwargs)

    monkeypatch.setattr(PageObject, "extract_text", record)
    result = read_pdf(workspace, {"path": "long.pdf", "find": "Results", "max_chars": 500})
    assert result["match"] == {"find": "Results", "page": 1}
    assert result["truncated"]
    assert len(extracted) == 1
