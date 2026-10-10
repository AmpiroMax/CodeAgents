"""Metadata lookups behind bibliography / verify_citations / save_report:
time budget, cached misses, failures reported as failures (review finding
13), and the [network] policy (they are READ_ONLY tools, so they check the
policy themselves). No real network."""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from codeagents.core import permissions as P
from codeagents.core.permissions import NetworkMode, NetworkPolicy, PermissionPolicy
from codeagents.core.workspace import Workspace
from codeagents.tools import citations as C
from codeagents.tools import evidence as E
from codeagents.tools import papers
from codeagents.tools import research as R
from codeagents.tools import web as web_tools

FIXTURES = Path(__file__).parent / "fixtures" / "research"
CROSSREF_ITEM = {
    "DOI": "10.1126/SCIROBOTICS.ABC",
    "title": ["A Soft Robotic Hand"],
    "author": [{"given": "Grace", "family": "Hopper"}],
    "issued": {"date-parts": [[2024, 5, 2]]},
}


class Router:
    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.calls: list[str] = []
        self.lock = threading.Lock()

    def __call__(self, url: str, *, headers: dict[str, str] | None = None, timeout: int = 30):
        with self.lock:
            self.calls.append(url)
        for prefix, body in self.routes.items():
            if url.startswith(prefix):
                if callable(body):
                    body = body(url)
                if isinstance(body, Exception):
                    raise body
                return 200, body if isinstance(body, str) else json.dumps(body)
        raise AssertionError(f"unexpected URL {url}")


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.crossref.org/x", code, "err", {}, io.BytesIO(b""))


@pytest.fixture
def route(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(papers, "_secret", lambda provider: None)
    monkeypatch.delenv("CROSSREF_MAILTO", raising=False)
    monkeypatch.delenv("CODEAGENTS_CONTACT_EMAIL", raising=False)

    def make(routes: dict[str, Any]) -> Router:
        router = Router(routes)
        monkeypatch.setattr(web_tools, "_http_get_text", router)
        return router

    return make


@pytest.fixture
def policy(monkeypatch: pytest.MonkeyPatch):
    def use(mode: NetworkMode, allow: tuple[str, ...] = ()) -> None:
        pol = PermissionPolicy(network=NetworkPolicy(mode=mode, allow_domains=allow))
        monkeypatch.setattr(P, "load_default_policy", lambda: pol)

    return use


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    ws = Workspace.from_path(tmp_path)
    ws.chat_id = "chat-lookups"
    return ws


# ── 13. budget, cached misses, failures ───────────────────────────────


def test_lookups_run_in_parallel_under_one_deadline(monkeypatch: pytest.MonkeyPatch, route) -> None:
    route({})
    release = threading.Event()

    def crossref(doi: str) -> dict[str, Any] | None:
        if doi.endswith("slow"):
            release.wait(5)
            return None
        time.sleep(0.2)
        return {"title": f"Paper {doi}", "authors": ["A. B"], "year": 2024}

    monkeypatch.setattr(papers, "_crossref_by_doi", crossref)
    monkeypatch.setattr(papers, "LOOKUP_BUDGET_SECONDS", 0.7)
    refs = [{"ref": f"r{i}", "doi": f"10.1000/{i}"} for i in range(6)]
    start = time.monotonic()
    try:
        out = papers.lookup_metadata(refs + [{"ref": "slow", "doi": "10.1000/slow"}])
    finally:
        release.set()
    elapsed = time.monotonic() - start
    assert elapsed < 1.0  # serially: 6 x 0.2 s plus the stuck one
    assert all(out[f"r{i}"]["title"] == f"Paper 10.1000/{i}" for i in range(6))
    assert "timed out" in C.lookup_error(out["slow"])


def test_misses_are_cached_briefly_and_failures_are_not(workspace: Workspace, route) -> None:
    feed = (FIXTURES / "arxiv_dexterous.xml").read_text(encoding="utf-8")
    answers: dict[str, Any] = {"10.1000/missing": _http_error(404),
                               "10.1000/down": urllib.error.URLError("timed out")}

    def crossref(url: str) -> Any:
        doi = url.split("/works/", 1)[1].split("?")[0]
        return answers[doi]

    http = route({papers.ARXIV_API_URL: feed, papers.CROSSREF_WORKS_URL: crossref})
    refs = [{"ref": "a", "arxiv_id": "9912.99999"}, {"ref": "d", "doi": "10.1000/missing"},
            {"ref": "x", "doi": "10.1000/down"}]
    first = papers.lookup_metadata(refs, workspace=workspace)
    assert first["a"] is None and first["d"] is None  # the APIs answered: not found
    assert "network error" in C.lookup_error(first["x"])
    n = len(http.calls)
    again = papers.lookup_metadata(refs, workspace=workspace)
    assert again["a"] is None and again["d"] is None
    assert [u for u in http.calls[n:]] == [papers.CROSSREF_WORKS_URL + "/10.1000/down"]


def test_failed_lookup_is_reported_as_unchecked_not_as_a_bad_id() -> None:
    report = "DexUMI reaches far (arXiv:2505.21864) and a soft hand (doi:10.1000/x).\n"
    failing = {
        "arxiv:2505.21864": {C.LOOKUP_ERROR: "arXiv: network error: timed out"},
        "doi:10.1000/x": None,
    }
    res = C.verify_report(report, lookup=lambda refs: {r["ref"]: failing[r["ref"]] for r in refs})
    details = {m.ref: m.detail for m in res.warnings if m.kind == "unverified"}
    assert "could not be checked" in details["arxiv:2505.21864"]
    assert "timed out" in details["arxiv:2505.21864"]
    assert "check the id" in details["doi:10.1000/x"]

    def broken(refs: list[dict[str, Any]]) -> dict[str, Any]:
        raise RuntimeError("socket closed")

    res = C.verify_report(report, lookup=broken)
    assert all("could not be checked" in m.detail for m in res.warnings if m.kind == "unverified")


def test_verify_citations_does_not_repeat_lookups(workspace: Workspace, monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake(refs: list[dict[str, Any]], ws: Workspace) -> dict[str, Any]:
        calls.append([r["ref"] for r in refs])
        return {r["ref"]: None for r in refs}

    monkeypatch.setattr(E, "_lookup", fake)
    E.EvidenceLedger.for_workspace(workspace).record_open(
        url="https://doi.org/10.1000/abc", via="web_fetch", text="A page about hands.")
    E.verify_citations(workspace, {"content": "Hands are soft [S1]. See arXiv:2505.21864."})
    assert calls == [["S1"], ["arxiv:2505.21864"]]


# ── network policy ────────────────────────────────────────────────────


def test_never_policy_skips_lookups_and_says_so(workspace: Workspace, route, policy) -> None:
    policy(NetworkMode.NEVER)
    http = route({})
    out = papers.lookup_metadata([{"ref": "a", "arxiv_id": "2403.12421"},
                                  {"ref": "d", "doi": "10.1000/x"},
                                  {"ref": "t", "title": "Some paper title here"}], workspace=workspace)
    assert http.calls == []
    assert all(out[k][C.LOOKUP_SKIPPED] for k in "adt")
    assert 'policy = "never"' in C.lookup_error(out["a"])

    led = E.EvidenceLedger.for_workspace(workspace)
    led.record_open(url="2403.12421", via="read_pdf", text="Pre-grasp policy text.", title="Pre-grasp")
    E.note(workspace, {"source": "S1", "quote": "Pre-grasp policy text."})
    res = E.verify_citations(workspace, {"content": "The pre-grasp policy [S1]."})
    assert res["ok"] is True and "network" in res
    assert "not checked" in res["network"] and res["mismatches"] == []
    bib = E.bibliography(workspace, {})
    assert "network" in bib and bib["markdown"].startswith("## References\n\n[S1]")
    saved = R.save_report(workspace, {"path": "reports/r.md", "content": "Policy [S1].\n"})
    assert saved["status"] == "saved" and "network" in saved
    assert http.calls == []


def test_allow_domains_still_reach_arxiv_under_never(workspace: Workspace, route, policy) -> None:
    policy(NetworkMode.NEVER, allow=("arxiv.org",))
    feed = (FIXTURES / "arxiv_dexterous.xml").read_text(encoding="utf-8")
    http = route({papers.ARXIV_API_URL: feed})
    out = papers.lookup_metadata([{"ref": "a", "arxiv_id": "2403.12421"},
                                  {"ref": "d", "doi": "10.1000/x"}], workspace=workspace)
    assert out["a"]["authors"][0] == "Tianhao Wu"
    assert out["d"][C.LOOKUP_SKIPPED] and "api.crossref.org" in C.lookup_error(out["d"])
    assert all(u.startswith(papers.ARXIV_API_URL) for u in http.calls)


def test_ask_policy_needs_an_approved_host(workspace: Workspace, route, policy) -> None:
    policy(NetworkMode.ASK)
    crossref = {"message": CROSSREF_ITEM}
    http = route({papers.CROSSREF_WORKS_URL: crossref})
    out = papers.lookup_metadata([{"ref": "d", "doi": "10.1126/scirobotics.abc"}], workspace=workspace)
    assert out["d"][C.LOOKUP_SKIPPED] and 'policy = "ask"' in C.lookup_error(out["d"])
    assert http.calls == []
    P.WorkspaceApprovalStore(workspace.root).approve_network_host("crossref.org")
    out = papers.lookup_metadata([{"ref": "d", "doi": "10.1126/scirobotics.abc"}], workspace=workspace)
    assert out["d"]["authors"] == ["Grace Hopper"]


def test_always_policy_looks_up_without_a_note(workspace: Workspace, route, policy) -> None:
    policy(NetworkMode.ALWAYS)
    feed = (FIXTURES / "arxiv_dexterous.xml").read_text(encoding="utf-8")
    http = route({papers.ARXIV_API_URL: feed})
    E.EvidenceLedger.for_workspace(workspace).record_open(
        url="2403.12421", via="read_pdf", text="Pre-grasp policy text.")
    bib = E.bibliography(workspace, {})
    assert "network" not in bib and "Tianhao Wu" in bib["markdown"]
    assert len(http.calls) == 1
