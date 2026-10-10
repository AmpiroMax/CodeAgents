"""Duplicate detection: canonical URLs (exact) and MinHash LSH (wire copies).

Exact duplicates — the same story reached through two feeds, tracking
parameters, ``www.``/``m.`` hosts, AMP paths — collapse onto one canonical
URL. Near duplicates — an agency text reprinted by several outlets — are
found with MinHash over word 5-shingles and a datasketch LSH index at
Jaccard >= 0.8; they are stored with ``dup_of`` pointing at the first copy
so they count as extra sources of the story without being re-embedded.
"""

from __future__ import annotations

import re
from typing import Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

NUM_PERM = 128
SCHEME = "affine32"
SHINGLE = 5
# Shorter texts give unreliable Jaccard estimates; they are only deduped by URL.
MIN_SHINGLES = 8

_TRACKING_PARAMS = {
    "fbclid", "gclid", "yclid", "dclid", "msclkid", "mc_cid", "mc_eid", "igshid",
    "_ga", "_gl", "ref", "ref_src", "ref_url", "src", "cmpid", "ncid", "ito", "ocid",
    "sr_share", "share", "smid", "spm", "at_medium", "at_campaign", "rss", "from",
    "utm", "oc", "guccounter", "guce_referrer", "guce_referrer_sig", "output",
    "traffic_source", "maca", "xtor",
}
_MOBILE_PREFIXES = ("www.", "m.", "amp.", "mobile.")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def canonical_url(url: str) -> str:
    """Normalise ``url`` so trivially different links to one page compare equal."""
    url = (url or "").strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"}:
        return url
    host = (parts.hostname or "").lower().rstrip(".")
    for prefix in _MOBILE_PREFIXES:
        if host.startswith(prefix) and host.count(".") >= 2:
            host = host[len(prefix) :]
            break
    port = parts.port
    if port and port not in {80, 443}:
        host = f"{host}:{port}"
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    # AMP variants: /amp/..., /.../amp, ?amp
    path = re.sub(r"(^|/)amp(/|$)", r"\1", path) or "/"
    if path.endswith("/index.html") or path.endswith("/index.htm"):
        path = path.rsplit("/", 1)[0] + "/"
    if len(path) > 1:
        path = path.rstrip("/")
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
        and k.lower() != "amp"
    ]
    query.sort()
    return urlunsplit(("https", host, path, urlencode(query), ""))


def display_url(url: str) -> str:
    """``url`` without tracking parameters and fragment, host and path untouched."""
    try:
        parts = urlsplit((url or "").strip())
    except ValueError:
        return url
    if parts.scheme.lower() not in {"http", "https"}:
        return url
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


def url_domain(url: str) -> str:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""
    for prefix in _MOBILE_PREFIXES:
        if host.startswith(prefix) and host.count(".") >= 2:
            return host[len(prefix) :]
    return host


def shingles(text: str, size: int = SHINGLE) -> set[str]:
    words = [w.lower() for w in _WORD_RE.findall(text or "")]
    if len(words) < size:
        return set()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def _minhash(**kwargs):
    from datasketch import MinHash

    try:
        # datasketch >= 2.0 wants the permutation scheme pinned when hash
        # values are restored; pin it on creation too so both sides agree.
        return MinHash(scheme=SCHEME, **kwargs)
    except TypeError:  # datasketch < 2.0: a single (legacy) scheme
        return MinHash(**kwargs)


def minhash(text: str):
    """MinHash of ``text`` (``None`` when too short to compare reliably)."""
    grams = shingles(text)
    if len(grams) < MIN_SHINGLES:
        return None
    mh = _minhash(num_perm=NUM_PERM)
    mh.update_batch([g.encode("utf-8") for g in grams])
    return mh


def minhash_to_bytes(mh) -> bytes:
    import numpy as np

    return np.asarray(mh.hashvalues, dtype=np.uint64).tobytes()


def minhash_from_bytes(raw: bytes):
    import numpy as np

    values = np.frombuffer(raw, dtype=np.uint64)
    return _minhash(num_perm=len(values), hashvalues=values)


class NearDuplicateIndex:
    """MinHash LSH over recent articles; ``match`` returns the earliest copy."""

    def __init__(self, threshold: float = 0.8) -> None:
        from datasketch import MinHashLSH

        self.threshold = threshold
        self._lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
        self._hashes: dict[str, object] = {}

    def __len__(self) -> int:
        return len(self._hashes)

    def add(self, key: int | str, mh) -> None:
        name = str(key)
        if mh is None or name in self._hashes:
            return
        self._lsh.insert(name, mh)
        self._hashes[name] = mh

    def match(self, mh) -> str | None:
        if mh is None:
            return None
        best: tuple[float, str] | None = None
        for key in self._lsh.query(mh):
            score = mh.jaccard(self._hashes[key])
            if score >= self.threshold and (best is None or score > best[0]):
                best = (score, key)
        return best[1] if best else None

    @classmethod
    def from_rows(cls, rows: Iterable[tuple[int, bytes]], threshold: float = 0.8):
        index = cls(threshold)
        for key, raw in rows:
            if raw:
                index.add(key, minhash_from_bytes(raw))
        return index


__all__ = [
    "NearDuplicateIndex",
    "canonical_url",
    "display_url",
    "minhash",
    "minhash_from_bytes",
    "minhash_to_bytes",
    "shingles",
    "url_domain",
]
