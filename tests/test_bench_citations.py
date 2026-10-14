"""Citation check on the three 2026-10-10 dexterous reports.

``fixtures/bench/dexterous/arxiv.xml`` is the arXiv API answer for every ID
those reports cite (abstracts stripped), so no test touches the network.
"""

from __future__ import annotations

import io
import shutil
import urllib.error
from pathlib import Path

import pytest

from codeagents.bench import citations
from codeagents.bench.graders import GradeContext, RunArtifacts, grade_run
from codeagents.bench.tasks import load_tasks

FIXTURES = Path(__file__).parent / "fixtures" / "bench" / "dexterous"
RECORDS = citations.parse_arxiv_feed((FIXTURES / "arxiv.xml").read_bytes())
(TASK,) = load_tasks(only=["dexterous"])


@pytest.fixture(autouse=True)
def _api_up(monkeypatch) -> None:
    monkeypatch.setattr(citations, "_api_down_until", 0.0)


def _lookup(ids: list[str]) -> dict[str, citations.ArxivRecord]:
    return {i: RECORDS[i] for i in ids if i in RECORDS}


def _grade(tmp_path: Path, report: str, lookup=_lookup):
    ws = tmp_path / "workspace"
    ws.mkdir()
    shutil.copy(FIXTURES / report, ws / "report.md")
    context = GradeContext(arxiv_lookup=lookup, use_research_verifier=False)
    return grade_run(RunArtifacts(TASK, ws, tmp_path), context)


def _by_id(grade) -> dict[str, dict]:
    return {paper["arxiv_id"]: paper for paper in grade.details["papers"]}


def test_arxiv_feed_parsing() -> None:
    assert len(RECORDS) == 18
    record = RECORDS["2610.10283"]
    assert record.title == "Temporal Visuo-Tactile Learning for Dexterous Grasp Stability"
    assert "Ken Nakahara" in record.authors and "Roberto Calandra" in record.authors


def test_gemma_report_passes_every_paper_real(tmp_path: Path) -> None:
    # Graded 8.3 by hand: 5 real papers, no invented authors (most omitted).
    grade = _grade(tmp_path, "gemma4_31b.md")
    assert grade.passed, grade.summary
    assert grade.details["statuses"] == {"real": 5}
    papers = _by_id(grade)
    assert papers["2610.10283"]["authors_matched"] == 2  # "K. Nakahara, R. Calandra et al."
    assert papers["2610.12470"]["authors_listed"] == 0  # "(см. в статье, напр., Samsung …)"


def test_gpt_oss_report_fails_on_invented_authors(tmp_path: Path) -> None:
    # Graded by hand: "X. Liu et al." etc. are wrong for all three arXiv papers.
    grade = _grade(tmp_path, "gpt-oss_20b.md")
    assert not grade.passed
    assert grade.details["statuses"] == {"mismatch": 3}
    assert "3 resolvable arXiv papers (< 5)" in grade.summary
    assert "Tianhao Wu" in _by_id(grade)["2403.12421"]["reasons"][0]


def test_qwen_report_fails_with_recycled_author_lists(tmp_path: Path) -> None:
    grade = _grade(tmp_path, "qwen3.6_27b.md")
    assert not grade.passed
    papers = _by_id(grade)
    assert len(papers) == 8
    # Same invented author list on several papers.
    for arxiv_id in ("2602.21811", "2505.21864", "2605.05241", "2505.11709", "2606.19340"):
        assert papers[arxiv_id]["status"] == "mismatch"
    # Institutions only: nothing to check but the title.
    assert papers["2610.12046"]["status"] == "real"
    # Wrong subtitle ("Benchmark, and Demonstration").
    assert papers["2502.00396"]["status"] == "mismatch"
    assert any("title differs" in r for r in papers["2502.00396"]["reasons"])
    assert grade.details["statuses"]["mismatch"] == 6


def test_unknown_id_is_fabricated(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "report.md").write_text(
        "## 1. Imaginary Hands\n- **Authors:** A. Nobody\n- arXiv: https://arxiv.org/abs/2609.99999\n"
    )
    grade = grade_run(
        RunArtifacts(TASK, ws, tmp_path),
        GradeContext(arxiv_lookup=_lookup, use_research_verifier=False),
    )
    assert grade.details["statuses"] == {"fabricated": 1} and "1 fabricated" in grade.summary


def test_missing_report_fails(tmp_path: Path) -> None:
    (tmp_path / "workspace").mkdir()
    grade = grade_run(RunArtifacts(TASK, tmp_path / "workspace", tmp_path))
    assert not grade.passed and grade.summary == "no report.md" and not grade.error


def test_unreachable_arxiv_is_a_grader_error(tmp_path: Path) -> None:
    def down(ids):
        raise citations.ArxivUnavailable("arXiv API unavailable: timed out")

    grade = _grade(tmp_path, "gemma4_31b.md", lookup=down)
    assert grade.error.startswith("arXiv API unavailable") and not grade.passed


@pytest.mark.parametrize(
    "name, authors, expected",
    [
        ("K. Nakahara", ["Ken Nakahara"], True),
        ("Liu X.", ["Xinyang Liu"], True),
        ("Calandra", ["Roberto Calandra"], True),
        ("Xinyang Liu", ["Qingtao Liu", "Zhengnan Sun"], False),
        ("H. Kim", ["Jusuk Lee", "H. Jin Kim"], True),
        ("José García", ["Jose Garcia"], True),
    ],
)
def test_author_matching(name: str, authors: list[str], expected: bool) -> None:
    assert citations.author_matches(name, authors) is expected


def test_split_authors_drops_institutions_and_placeholders() -> None:
    assert citations.split_authors("K. Nakahara, R. Calandra et al. (TU Dresden)") == [
        "K. Nakahara",
        "R. Calandra",
    ]
    assert citations.split_authors("CMU, Keio University, UC Berkeley, Bosch Center for AI") == []
    assert citations.split_authors("(см. в статье, напр., Samsung Electronics/SNU)") == []
    assert citations.split_authors("ORCA Lab (University of Washington)") == []


def test_title_similarity_tolerates_truncation_not_a_different_subtitle() -> None:
    real = "Video2Sim2Real: Full-Stack Autonomous Dexterous Skill Acquisition from a Single Human Video"
    assert citations.title_similarity("Video2Sim2Real: Full-stack autonomous dexterous skill acquisition", real) >= 0.8
    cable = "Dexterous Cable Manipulation: Taxonomy, Multi-Fingered Hand Design, and Long-Horizon Manipulation"
    assert citations.title_similarity("Dexterous Cable Manipulation: Taxonomy, Benchmark, and Demonstration", cable) < 0.8


def test_lookup_arxiv_sends_one_query_and_retries(monkeypatch) -> None:
    calls: list[str] = []
    body = (FIXTURES / "arxiv.xml").read_bytes()

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        if len(calls) == 1:
            raise urllib.error.URLError("flaky")
        return io.BytesIO(body)

    monkeypatch.setattr(citations.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(citations.time, "sleep", lambda s: None)
    records = citations.lookup_arxiv(["2610.10283", "2403.12421"])
    assert len(calls) == 2 and "id_list=2403.12421%2C2610.10283" in calls[0]
    assert "2610.10283" in records


def test_lookup_arxiv_gives_up_with_arxiv_unavailable(monkeypatch) -> None:
    def down(request, timeout):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr(citations.urllib.request, "urlopen", down)
    monkeypatch.setattr(citations.time, "sleep", lambda s: None)
    with pytest.raises(citations.ArxivUnavailable):
        citations.lookup_arxiv(["2610.10283"])


def test_research_verifier_is_used_when_present(monkeypatch, tmp_path: Path) -> None:
    rows = [{"arxiv_id": f"2610.0000{i}", "status": "verified"} for i in range(5)]
    monkeypatch.setattr(citations, "research_verifier", lambda: (lambda text: rows))
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "report.md").write_text("# report")
    grade = grade_run(RunArtifacts(TASK, ws, tmp_path), GradeContext(arxiv_lookup=_lookup))
    assert grade.passed and grade.details["statuses"] == {"real": 5}


def test_unexpected_verifier_output_falls_back_to_arxiv(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(citations, "research_verifier", lambda: (lambda text: [{"what": "?"}]))
    grade = _grade_with_verifier(tmp_path)
    assert grade.details["statuses"] == {"real": 5}


def _grade_with_verifier(tmp_path: Path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    shutil.copy(FIXTURES / "gemma4_31b.md", ws / "report.md")
    return grade_run(RunArtifacts(TASK, ws, tmp_path), GradeContext(arxiv_lookup=_lookup))
