"""Story clusters: online assignment on every fetch, HDBSCAN re-clustering nightly.

Online: a new article joins the nearest *open* cluster — same embedding
model, last article within ``window_hours`` — when the cosine similarity to
its centroid is at least ``threshold`` (0.75 by default); otherwise it opens
a new cluster. Wire copies (``dup_of``) follow their original. Articles
without an embedding get a singleton cluster that is merged later, when the
embedding is backfilled.

Nightly: :func:`recluster` runs sklearn's HDBSCAN over the last few days of
embeddings, which repairs order effects of the greedy online pass (two
halves of one story that started as separate clusters). New groups inherit
the id most of their members already had, so links from the GUI and
digests stay stable.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np

from codeagents.news.store import Article, NewsStore


def assign_online(
    store: NewsStore,
    article_ids: Iterable[int],
    *,
    model: str | None,
    threshold: float = 0.75,
    window_hours: float = 72.0,
) -> dict[str, int]:
    """Attach ``article_ids`` to clusters; returns ``{"joined": n, "created": m}``."""
    articles = sorted(store.articles(article_ids), key=lambda a: a.ts)
    if not articles:
        return {"joined": 0, "created": 0}
    window = window_hours * 3600
    oldest = min(a.ts for a in articles) - window
    # Open clusters, kept in memory and updated with running means while
    # this batch is placed: cluster id -> [centroid, size, last_ts].
    open_: dict[int, list] = {
        c.id: [c.centroid, c.size, c.last_ts or 0.0]
        for c in (store.open_clusters(since=oldest, model=model) if model else [])
    }
    touched: set[int] = set()
    joined = created = 0
    pending_dups: list[Article] = []

    def _new_cluster(article: Article, vec: np.ndarray | None) -> int:
        nonlocal created
        created += 1
        cid = store.create_cluster(
            title=article.title,
            centroid=vec,
            model=model if vec is not None else None,
            ts=article.ts,
        )
        store.set_cluster([article.id], cid)
        return cid

    for article in articles:
        if article.dup_of is not None:
            pending_dups.append(article)
            continue
        vec, vec_model = store.embedding_of(article.id)
        if vec is None or vec_model != model:
            if article.cluster_id is None:
                _new_cluster(article, None)
            continue
        best, best_sim = None, -1.0
        for cid, (centroid, _size, last_ts) in open_.items():
            if last_ts < article.ts - window:
                continue
            sim = float(centroid @ vec)
            if sim > best_sim:
                best, best_sim = cid, sim
        previous = article.cluster_id
        if best is not None and best_sim >= threshold:
            entry = open_[best]
            if previous != best:
                merged = entry[0] * entry[1] + vec
                entry[0] = (merged / (np.linalg.norm(merged) or 1.0)).astype(np.float32)
                entry[1] += 1
            entry[2] = max(entry[2], article.ts)
            touched.add(best)
            joined += 1
            if previous == best:
                continue
            store.set_cluster([article.id], best)
            if previous is not None:
                # A backfilled article moves into a real story cluster; its
                # wire copies come along.
                store.set_cluster([d for d, _ in store.dups_of([article.id])], best)
                store.refresh_cluster_stats([previous])
                if store.cluster(previous) is None:
                    open_.pop(previous, None)
            continue
        if previous is not None:
            # Already placed (a backfilled singleton): give its cluster a centroid.
            store.update_cluster(previous, centroid=vec, model=model)
            cid = previous
            touched.add(cid)
        else:
            cid = _new_cluster(article, vec)
        open_[cid] = [vec, 1, article.ts]

    # Wire copies join the cluster of the article they copy.
    if pending_dups:
        originals = {a.id: a.cluster_id for a in store.articles({d.dup_of for d in pending_dups})}
        for dup in pending_dups:
            cid = originals.get(dup.dup_of)  # type: ignore[arg-type]
            if cid is None:
                cid = _new_cluster(dup, None)
            else:
                store.set_cluster([dup.id], cid)
            touched.add(cid)
    # Sizes, spans and centroids from the stored members (exact, unlike the
    # running means above, which only steer this pass).
    store.refresh_cluster_stats(touched)
    return {"joined": joined, "created": created}


def recluster(
    store: NewsStore,
    *,
    model: str,
    since: float,
    threshold: float = 0.75,
    min_cluster_size: int = 2,
) -> dict[str, int]:
    """Re-cluster articles embedded with ``model`` since ``since`` with HDBSCAN."""
    ids, matrix = store.embeddings(model=model, since=since)
    if len(ids) < max(3, min_cluster_size):
        return {"articles": len(ids), "clusters": 0, "changed": 0}
    from sklearn.cluster import HDBSCAN

    # Unit vectors: euclidean distance orders pairs exactly like cosine. No
    # allow_single_cluster — on a news day it lumps everything into one blob.
    labels = HDBSCAN(
        min_cluster_size=max(2, min_cluster_size),
        min_samples=1,
        metric="euclidean",
        copy=True,
    ).fit_predict(matrix.astype(np.float64))

    groups: dict[int, list[int]] = {}
    for idx, label in enumerate(labels):
        if label >= 0:
            groups.setdefault(int(label), []).append(idx)
    # HDBSCAN adapts to local density and can chain loosely related stories;
    # members far from their group's centroid fall back to noise.
    floor = threshold - 0.1
    final: list[list[int]] = []
    noise = [i for i, label in enumerate(labels) if label < 0]
    for members in groups.values():
        centroid = matrix[members].mean(axis=0)
        centroid /= np.linalg.norm(centroid) or 1.0
        sims = matrix[members] @ centroid
        keep = [m for m, s in zip(members, sims) if s >= floor]
        noise += [m for m, s in zip(members, sims) if s < floor]
        if len(keep) >= 2:
            final.append(keep)
        else:
            noise += keep

    current = {a.id: a.cluster_id for a in store.articles(ids)}
    claimed: set[int] = set()
    assignment: dict[int, int] = {}
    created = 0
    # Biggest groups pick their ids first.
    for members in sorted(final, key=len, reverse=True):
        votes = Counter(current.get(ids[m]) for m in members if current.get(ids[m]) is not None)
        cid = next((c for c, _ in votes.most_common() if c not in claimed), None)
        if cid is None:
            first = store.articles([ids[members[0]]])[0]
            cid = store.create_cluster(title=first.title, centroid=None, model=model, ts=first.ts)
            created += 1
        claimed.add(cid)
        for m in members:
            assignment[ids[m]] = cid
    for m in noise:
        aid = ids[m]
        cid = current.get(aid)
        if cid is None or cid in claimed:
            article = store.articles([aid])[0]
            cid = store.create_cluster(
                title=article.title, centroid=None, model=model, ts=article.ts
            )
            created += 1
        claimed.add(cid)
        assignment[aid] = cid

    changed = [aid for aid, cid in assignment.items() if current.get(aid) != cid]
    touched = {current.get(aid) for aid in changed} | {assignment[aid] for aid in changed}
    by_cluster: dict[int, list[int]] = {}
    for aid in changed:
        by_cluster.setdefault(assignment[aid], []).append(aid)
    for cid, members in by_cluster.items():
        store.set_cluster(members, cid)
    # Wire copies follow their originals.
    for dup_id, original in store.dups_of(changed):
        store.set_cluster([dup_id], assignment[original])
    touched.discard(None)
    store.refresh_cluster_stats(touched)  # type: ignore[arg-type]
    _retitle(store, {assignment[aid] for aid in changed})
    return {
        "articles": len(ids),
        "clusters": len(final),
        "changed": len(changed),
        "created": created,
    }


def _retitle(store: NewsStore, cluster_ids: Iterable[int]) -> None:
    """Title a cluster after its member closest to the centroid."""
    members = store.cluster_members(cluster_ids)
    centroids = store.cluster_centroids(members)
    for cid, article_ids in members.items():
        if not article_ids:
            continue
        best_title = None
        if cid in centroids:
            centroid, model = centroids[cid]
            best = -2.0
            for article in store.articles(article_ids):
                if article.dup_of is not None:
                    continue
                vec, vec_model = store.embedding_of(article.id)
                if vec is None or vec_model != model:
                    continue
                sim = float(vec @ centroid)
                if sim > best:
                    best, best_title = sim, article.title
        if best_title is None:
            best_title = store.articles(article_ids[:1])[0].title
        store.update_cluster(cid, title=best_title)


__all__ = ["assign_online", "recluster"]
