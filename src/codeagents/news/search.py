"""Search the local news store: FTS5 keywords + embedding similarity, fused.

Keyword side: SQLite FTS5 (bm25, title weighted 5×) with prefix terms and a
crude stem for long words, so "выборы" also finds "выборах". All terms are
required first; if nothing matches, any term will do. Semantic side: cosine
similarity between the query embedding and stored article embeddings of the
same model. The two rankings are merged with reciprocal-rank fusion.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from codeagents.news.embed import Embedder
from codeagents.news.store import NewsStore
from codeagents.news.views import article_dict

RRF_K = 60
SEMANTIC_FLOOR = 0.35
_TOKEN_RE = re.compile(r"[\w\-]+", re.UNICODE)
_STOP = {
    "the", "a", "an", "of", "on", "in", "for", "and", "or", "to", "with", "about", "news",
    "и", "в", "во", "на", "о", "об", "по", "с", "со", "за", "для", "из", "к", "от", "что",
    "как", "новости", "новость", "про",
}


def _stem(word: str) -> str:
    # Drop inflectional endings of long words so prefix matching does the rest.
    if len(word) >= 7:
        return word[:-2]
    if len(word) >= 5:
        return word[:-1]
    return word


def fts_query(query: str, *, any_term: bool = False) -> str:
    terms: list[str] = []
    for token in _TOKEN_RE.findall(query.lower()):
        token = token.strip("-")
        if not token or token in _STOP:
            continue
        stem = _stem(token).replace('"', "")
        terms.append(f'"{stem}"*')
    joiner = " OR " if any_term else " AND "
    return joiner.join(terms[:12])


def search_news(
    store: NewsStore,
    query: str,
    *,
    since: float | None = None,
    until: float | None = None,
    lang: str | None = None,
    limit: int = 10,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """``{"results": [...], "mode": "keyword|semantic|hybrid"}`` newest-relevant first."""
    limit = max(1, min(int(limit), 50))
    pool = max(limit * 4, 40)
    keyword: list[int] = []
    match = fts_query(query)
    if store.has_fts:
        keyword = [aid for aid, _ in store.keyword_search(
            match, since=since, until=until, lang=lang, limit=pool)]
        if not keyword:
            keyword = [aid for aid, _ in store.keyword_search(
                fts_query(query, any_term=True), since=since, until=until, lang=lang, limit=pool)]
    else:
        terms = [t for t in _TOKEN_RE.findall(query.lower()) if t not in _STOP]
        keyword = store.like_search(terms, since=since, lang=lang, limit=pool)

    semantic: list[tuple[int, float]] = []
    semantic_error = None
    if embedder is not None and query.strip():
        qvec = embedder.embed_one(query)
        use_model = embedder.model
        if qvec is not None and use_model:
            ids, matrix = store.embeddings(model=use_model, since=since, until=until, lang=lang)
            if ids:
                sims = matrix @ qvec
                top = np.argsort(-sims)[:pool]
                semantic = [(ids[i], float(sims[i])) for i in top if sims[i] >= SEMANTIC_FLOOR]
        elif qvec is None:
            semantic_error = embedder.error

    scores: dict[int, float] = {}
    how: dict[int, set[str]] = {}
    for rank, aid in enumerate(keyword):
        scores[aid] = scores.get(aid, 0.0) + 1.0 / (RRF_K + rank)
        how.setdefault(aid, set()).add("keyword")
    similarity = dict(semantic)
    for rank, (aid, _sim) in enumerate(semantic):
        scores[aid] = scores.get(aid, 0.0) + 1.0 / (RRF_K + rank)
        how.setdefault(aid, set()).add("semantic")
    ranked = sorted(scores, key=lambda aid: scores[aid], reverse=True)[:limit]
    articles = {a.id: a for a in store.articles(ranked)}
    cluster_sizes: dict[int, int] = {}
    results = []
    for aid in ranked:
        article = articles.get(aid)
        if article is None:
            continue
        row = article_dict(article)
        if article.cluster_id is not None:
            if article.cluster_id not in cluster_sizes:
                cluster = store.cluster(article.cluster_id)
                cluster_sizes[article.cluster_id] = cluster.size if cluster else 1
            row["story_id"] = article.cluster_id
            row["story_size"] = cluster_sizes[article.cluster_id]
        row["match"] = "+".join(sorted(how[aid]))
        if aid in similarity:
            row["similarity"] = round(similarity[aid], 3)
        results.append(row)
    mode = "hybrid" if semantic and keyword else ("semantic" if semantic else "keyword")
    out: dict[str, Any] = {"results": results, "mode": mode}
    if semantic_error:
        out["semantic_unavailable"] = semantic_error[:200]
    return out


__all__ = ["fts_query", "search_news"]
