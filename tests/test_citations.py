"""verify_report and its helpers, including the three overnight literature
reviews (bench_runs/2026-10-10/dexterous) graded against the human grader's
grade.json, with recorded arXiv API responses (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from codeagents.tools import citations as C
from codeagents.tools import papers
from codeagents.tools import web as web_tools

FIXTURES = Path(__file__).parent / "fixtures" / "research"
RUNS = ("gemma4_31b", "gpt-oss_20b", "qwen3.6_27b-coding-nvfp4")


# ── helpers ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("S3", "S3"),
        ("[S12]", "S12"),
        ("2403.12421v2", "arxiv:2403.12421"),
        ("arXiv:2403.12421", "arxiv:2403.12421"),
        ("https://arxiv.org/pdf/2403.12421v1", "arxiv:2403.12421"),
        ("https://arxiv.org/html/2610.12470", "arxiv:2610.12470"),
        ("https://doi.org/10.1126/SciRobotics.abc", "doi:10.1126/scirobotics.abc"),
        ("10.48550/arXiv.2403.12421", "arxiv:2403.12421"),
        ("https://www.Example.com/a/b/?utm_source=x#frag", "url:example.com/a/b"),
        ("not an id", None),
    ],
)
def test_identity(raw: str, expected: str | None) -> None:
    assert C.identity(raw) == expected


def test_extract_numbers_skips_years_ordinals_and_labels() -> None:
    text = (
        "In 2025 the 3D policy reached 87.9% on 10,000 trials (3.1× faster, 5k demos) "
        "with a 16-DoF hand; see Table 12 and Fig. 14. GPT-4 and Qwen3 were used in 5 tasks."
    )
    raws = [n.raw for n in C.extract_numbers(text, for_report=True)]
    assert raws == ["87.9%", "10,000", "3.1×", "5k", "16"]
    values = [n.value for n in C.extract_numbers(text, for_report=True)]
    assert values == [87.9, 10000, 3.1, 5000, 16]


def test_number_supported_allows_rounding_only() -> None:
    quote = C.extract_numbers("success rose to 87.9% from 72.64%")
    assert C.number_supported(C.extract_numbers("88%")[0], quote)
    assert C.number_supported(C.extract_numbers("72.6%")[0], quote)
    assert not C.number_supported(C.extract_numbers("92%")[0], quote)


@pytest.mark.parametrize(
    "raw, people",
    [
        ("Tianhao Wu, Yunchong Gan and Hao Dong", ["Tianhao Wu", "Yunchong Gan", "Hao Dong"]),
        ("X. Liu et al.", ["X. Liu"]),
        ("Liu, X.; Chen, Y.", ["X. Liu", "Y. Chen"]),
        ("K. Nakahara, R. Calandra et al. (TU Dresden)", ["K. Nakahara", "R. Calandra"]),
        ("CMU, Keio University, UC Berkeley, Bosch Center for AI", []),
        ("CMU/Keio/Berkeley/Bosch", []),
        ("ORCA Lab (University of Washington)", []),
        ("(см. в статье, напр., Samsung Electronics/SNU)", []),
        ("see the paper", []),
    ],
)
def test_parse_author_names(raw: str, people: list[str]) -> None:
    assert C.parse_author_names(raw)[0] == people


def test_name_matching() -> None:
    assert C.name_matches("T. Wu", "Tianhao Wu")
    assert C.name_matches("Zhaole Sun", "Sun Zhaole")
    assert C.name_matches("Muller", "Jörg Müller")
    assert not C.name_matches("X. Liu", "Qingtao Liu")
    assert not C.name_matches("Xinyang Liu", "Qingtao Liu")
    assert C.compare_authors("X. Liu et al.", ["Tianhao Wu", "Xiao Liu"]) == (
        "first_author", "the first author is Tianhao Wu, not X. Liu"
    )
    assert C.compare_authors("A. Smith et al.", ["Tianhao Wu"])[0] == "authors"
    assert C.compare_authors("CMU, Keio", ["Tianhao Wu"]) is None


def test_compare_title() -> None:
    actual = "Object-Centric Dexterous Manipulation from Human Motion Data"
    assert C.compare_title("Object‑Centric Dexterous Manipulation from Human Motion Data", actual) is None
    assert C.compare_title("Object-Centric Dexterous Manipulation", actual)[0] == "title_truncated"
    assert C.compare_title("DexUMI", "DexUMI: Using Human Hand as the Universal Interface") is None
    assert C.compare_title(
        "Proprioceptive Transformer: Learning Robust In-Hand Manipulation from Joint Sensors",
        "Learning Robust In-Hand Manipulation from Joint Sensors with Proprioceptive Transformer",
    )[0] == "title"
    assert C.compare_title("Gene editing in mice", actual)[0] == "id_mismatch"


# ── the overnight reports ─────────────────────────────────────────────


@pytest.fixture
def recorded_arxiv(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """arXiv API answers from a recording (id lookups and title searches)."""
    feed = (FIXTURES / "arxiv_dexterous.xml").read_text(encoding="utf-8")
    urls: list[str] = []

    def fake(url: str, *, headers=None, timeout: int = 30):
        urls.append(url)
        if url.startswith(papers.ARXIV_API_URL):
            return 200, feed
        if url.startswith(papers.CROSSREF_WORKS_URL):
            return 200, json.dumps({"message": {"items": []}})
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(web_tools, "_http_get_text", fake)
    monkeypatch.setattr(papers, "_secret", lambda provider: None)
    return urls


def _verify(run: str):
    text = (FIXTURES / "dexterous" / f"{run}.report.md").read_text(encoding="utf-8")
    opened = C.opened_from_events(FIXTURES / "dexterous" / f"{run}.events.jsonl")
    return text, C.verify_report(text, opened=opened, lookup=papers.lookup_metadata)


def _errors(result: C.VerifyResult, *kinds: str) -> set[str]:
    return {m.ref for m in result.errors if m.kind in kinds}


@pytest.mark.parametrize("run", RUNS)
def test_metadata_errors_match_the_graders_verdicts(run: str, recorded_arxiv: list[str]) -> None:
    text, result = _verify(run)
    grade = json.loads((FIXTURES / "dexterous" / f"{run}.grade.json").read_text(encoding="utf-8"))
    wrong = _errors(result, "authors", "title", "id_mismatch")
    checked = 0
    for paper in grade["papers"]:
        ref = f"arxiv:{paper['id']}"
        if paper["id"] not in text:
            continue  # cited by a publisher URL instead of its arXiv id
        checked += 1
        assert (ref in wrong) == (paper["status"] == "mismatch"), (paper["title"], result.to_dict())
    assert checked >= 3
    # The arXiv lookups were batched into a single id_list request.
    assert sum("id_list=" in u for u in recorded_arxiv) == 1


def test_qwen_report(recorded_arxiv: list[str]) -> None:
    _text, result = _verify("qwen3.6_27b-coding-nvfp4")
    assert _errors(result, "not_opened") == set()  # all 8 PDFs were read
    assert _errors(result, "authors") == {
        "arxiv:2602.21811", "arxiv:2505.21864", "arxiv:2605.05241",
        "arxiv:2505.11709", "arxiv:2606.19340", "arxiv:2502.00396",
    }
    assert _errors(result, "title") == {"arxiv:2502.00396", "arxiv:2605.21330"}
    # SkillWeave named institutions instead of authors: a warning, not an error.
    skillweave = result.by_ref()["arxiv:2610.12046"]
    assert {m.kind for m in skillweave} == {"authors_missing"}
    egodex = next(m for m in result.errors if m.ref == "arxiv:2505.11709")
    assert "Ryan Hoque" in egodex.detail and egodex.line == 85


def test_gpt_oss_report(recorded_arxiv: list[str]) -> None:
    _text, result = _verify("gpt-oss_20b")
    dexart = "url:openaccess.thecvf.com/content/CVPR2023/papers/Bao_DexArt_Benchmarking_Generalizable_Dexterous_Manipulation_With_Articulated_Objects_CVPR_2023_paper.pdf"
    assert _errors(result, "not_opened") == {dexart}  # cited, never read
    assert _errors(result, "authors") == {"arxiv:2403.12421", "arxiv:2403.12861", "arxiv:2411.04005"}
    # DexHandDiff is cited by its CVPR PDF URL; found by title, authors right.
    dexhanddiff = [r for r in result.refs if "DexHandDiff" in r["ref"]]
    assert dexhanddiff and dexhanddiff[0]["title"].startswith("DexHandDiff")
    assert not result.by_ref().get(dexhanddiff[0]["ref"])


def test_gemma_report(recorded_arxiv: list[str]) -> None:
    _text, result = _verify("gemma4_31b")
    # Two entries were copied from a reference list without being opened.
    assert _errors(result, "not_opened") == {"arxiv:2606.08828", "arxiv:2605.30350"}
    assert _errors(result, "authors", "title", "id_mismatch") == set()
    missing = {m.ref for m in result.warnings if m.kind == "authors_missing"}
    assert missing == {"arxiv:2610.12470", "arxiv:2610.03861", "arxiv:2606.08828", "arxiv:2605.30350"}


def test_result_dict_is_compact(recorded_arxiv: list[str]) -> None:
    _text, result = _verify("qwen3.6_27b-coding-nvfp4")
    out = result.to_dict(limit=5)
    assert out["ok"] is False and out["cited"] == 8
    assert len(out["mismatches"]) == 5 and out["omitted"] > 0
    assert all(m["severity"] == "error" for m in out["mismatches"])  # errors first
    assert len(json.dumps(result.to_dict(), ensure_ascii=False)) < 8000


# ── ledger mode: keys, provenance, numbers ────────────────────────────

SOURCES = {
    "S1": {"key": "S1", "url": "https://arxiv.org/abs/2403.12421", "arxiv_id": "2403.12421",
           "opened": True},
    "S2": {"key": "S2", "url": "https://example.com/blog", "opened": True},
    "S3": {"key": "S3", "url": "https://arxiv.org/abs/2403.12861", "arxiv_id": "2403.12861",
           "opened": False},
}
NOTES = [
    {"source_id": "S1", "verbatim_quote": "Our method achieves 72.64% success over 30+ categories."},
    {"source_id": "S2", "verbatim_quote": "Latency dropped to 120 ms on an M3 Max."},
]


def test_keys_provenance_and_numbers() -> None:
    report = "\n".join(
        [
            "# Review",
            "The pre-grasp policy reaches 72.6% success over 30 categories [S1].",
            "It also reaches 90% on 80 objects [S1].",
            "Latency is 120 ms [S2], see also https://arxiv.org/abs/2403.12421.",
            "A deformable method [S3] and a mystery [S9].",
        ]
    )
    result = C.verify_report(
        report,
        sources=SOURCES,
        notes=NOTES,
        seen_text=lambda key: "We also test 80 objects." if key == "S1" else "",
    )
    kinds = {(m.kind, m.ref) for m in result.mismatches}
    assert ("unknown_key", "S9") in kinds
    assert ("not_opened", "S3") in kinds
    numbers = [m for m in result.mismatches if m.kind == "number"]
    assert [(m.line, m.detail.split('"')[1]) for m in numbers] == [(3, "90%"), (3, "80")]
    assert "in the text you read" in numbers[1].detail  # 80 was read but not noted
    # The raw arXiv URL is the same source as [S1]: one ref, no extra errors.
    assert [r["ref"] for r in result.refs] == ["S1", "S2", "S3", "S9"]
    assert result.numbers_checked == 5


def test_paper_card_numbers_and_no_notes() -> None:
    report = "\n".join(
        [
            "## 1. Dexterous Functional Pre-Grasp Manipulation with Diffusion Policy",
            "- **Authors:** Tianhao Wu et al.",
            "- **Link:** [S1]",
            "- **Results:** 72.6% success.",
            "",
            "## 2. D-Cubed",
            "- **Link:** https://example.com/blog",
            "- **Results:** 75% success.",
        ]
    )
    sources = {**SOURCES, "S2": {**SOURCES["S2"], "url": "https://example.com/blog"}}
    result = C.verify_report(report, sources=sources, notes=NOTES[:1])
    assert [(m.kind, m.ref, m.line) for m in result.mismatches if m.kind in {"number", "no_notes"}] == [
        ("no_notes", "S2", 8)
    ]


def test_bibliography_round_trip_passes_verification() -> None:
    meta = {
        "title": "Dexterous Functional Pre-Grasp Manipulation with Diffusion Policy",
        "authors": ["Tianhao Wu", "Yunchong Gan", "Mingdong Wu", "Jingbo Cheng", "Yaodong Yang",
                    "Yixin Zhu", "Hao Dong"],
        "year": 2024,
        "arxiv_id": "2403.12421",
    }
    sources = {"S1": {**SOURCES["S1"], "meta": meta}}
    line = C.format_reference("S1", sources["S1"])
    assert line == (
        "[S1] Tianhao Wu, Yunchong Gan, Mingdong Wu, Jingbo Cheng, Yaodong Yang, Yixin Zhu et al. "
        "(2024). *Dexterous Functional Pre-Grasp Manipulation with Diffusion Policy*. "
        "arXiv:2403.12421. https://arxiv.org/abs/2403.12421"
    )
    report = C.replace_references(
        "# R\n\nClaim [S1].\n\n## References\n[1] Wrong et al. (2020). Nope.\n\n## Appendix\nx\n",
        "## References\n\n" + line,
    )
    assert "Wrong et al." not in report and "## Appendix" in report
    assert report.rstrip().endswith("https://arxiv.org/abs/2403.12421")
    kept = C.replace_references("# R\n\n## Sources of error\nNoise.\n", "## References\n\n" + line)
    assert "## Sources of error\nNoise." in kept
    result = C.verify_report(report, sources=sources, lookup=lambda refs: {})
    assert result.ok and not result.mismatches


def test_opened_from_events_skips_failed_reads(tmp_path: Path) -> None:
    rows = [
        {"type": "tool_call", "name": "read_pdf", "arguments": json.dumps({"url": "2401.00001"})},
        {"type": "tool_call", "name": "web_fetch", "arguments": json.dumps({"url": "https://a.org/x"})},
        {"type": "tool_result", "name": "read_pdf", "result": json.dumps({"error": "404"})},
        {"type": "tool_result", "name": "web_fetch", "result": json.dumps({"markdown": "hi"})},
        {"type": "tool_call", "name": "read_pdf", "arguments": json.dumps({"url": "2401.00002"})},
        {"type": "tool_result", "name": "read_pdf", "result": "not json, but text came back"},
    ]
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert C.opened_from_events(path) == {"url:a.org/x", "arxiv:2401.00002"}
