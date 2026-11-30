"""Track in-flight provider requests and keep unloads from racing them."""

from __future__ import annotations

import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import Iterator
from urllib.parse import urlsplit

from codeagents.core.config import ModelProfile, ProviderConfig


class RuntimeModelBusy(RuntimeError):
    pass


class BackgroundEmbeddingDeferred(RuntimeModelBusy):
    """Lexical indexing can continue; retry missing vectors on a later pass."""


def endpoint_key(config: ProviderConfig) -> tuple[str, str, str]:
    url = urlsplit(config.base_url)
    host = url.netloc.lower()
    if url.hostname == "localhost":
        host = host.replace("localhost", "127.0.0.1", 1)
    path = url.path.rstrip("/")
    for suffix in ("/v1", "/api"):
        if path.endswith(suffix):
            path = path.removesuffix(suffix)
            break
    return url.scheme, host, path


def model_identity(backend: str, name: str) -> str:
    if backend == "ollama":
        from codeagents.core.runtime.providers.activity import model_key

        return model_key(name).casefold()
    return name


@dataclass(frozen=True)
class RequestModel:
    config: ProviderConfig
    backend: str
    name: str
    key: str | None = None

    def __hash__(self) -> int:
        return hash((self.config.id, self.config.base_url, self.backend, self.name, self.key))

    @property
    def endpoint(self) -> tuple[str, str, str]:
        return endpoint_key(self.config)

    @property
    def identity(self) -> str:
        return model_identity(self.backend, self.name)


_lock = threading.Lock()
_changed = threading.Condition(_lock)
_embedding_batch: RequestModel | None = None
_requests: Counter[RequestModel] = Counter()
_runs: Counter[RequestModel] = Counter()
_unloading: set[tuple[tuple[str, str, str], str | None]] = set()


def active_requests() -> dict[RequestModel, int]:
    with _lock:
        return dict(_requests | _runs)


@contextmanager
def background_embedding_batch(model: RequestModel) -> Iterator[None]:
    """Reserve at most one local batch. Foreground requests take the next turn."""
    global _embedding_batch
    with _changed:
        local_busy = any(r.config.locality == "local" for r in _requests.keys() | _runs.keys())
        if local_busy or _unloading:
            raise BackgroundEmbeddingDeferred("Local inference is busy.")
        _embedding_batch = model
        _requests[model] += 1
    try:
        yield
    finally:
        with _changed:
            _requests[model] -= 1
            if not _requests[model]:
                del _requests[model]
            _embedding_batch = None
            _changed.notify_all()


@contextmanager
def model_request(model: RequestModel, *, reserve_run: bool = False) -> Iterator[None]:
    endpoint = model.endpoint
    identity = model.identity
    active = _runs if reserve_run else _requests
    with _changed:
        if (endpoint, identity) in _unloading or (endpoint, None) in _unloading:
            raise RuntimeModelBusy(f"{model.name} is being unloaded. Retry the request.")
        active[model] += 1
        waiting = _embedding_batch is not None and model != _embedding_batch and model.config.locality == "local"
    try:
        if waiting:
            with _changed:
                _changed.wait_for(lambda: _embedding_batch is None)
        yield
    finally:
        with _lock:
            active[model] -= 1
            if not active[model]:
                del active[model]


@contextmanager
def model_unload(model: RequestModel, *, whole_endpoint: bool = False) -> Iterator[None]:
    endpoint = model.endpoint
    identity = None if whole_endpoint else model.identity
    lease = endpoint, identity
    with _lock:
        if any(r.endpoint == endpoint and (identity is None or r.identity == identity) for r in _requests.keys() | _runs.keys()):
            raise RuntimeModelBusy(f"{model.name} is processing a request.")
        if any(e == endpoint and (identity is None or i is None or identity == i) for e, i in _unloading):
            raise RuntimeModelBusy(f"{model.name} is already being unloaded.")
        _unloading.add(lease)
    try:
        yield
    finally:
        with _lock:
            _unloading.remove(lease)


def track_model_call(*, stream: bool = False, embedding: bool = False):
    """Keep the lease for the lifetime of the provider's response or generator."""
    def decorate(method):
        def target(provider, model: ModelProfile | str | None) -> RequestModel:
            config = provider.config
            backend = getattr(provider, "server", config.kind)
            if embedding:
                return RequestModel(config, backend, config.embedding_model or model or "")
            return RequestModel(config, backend, model.name, model.key)

        if stream:
            @wraps(method)
            def streamed(provider, *args, **kwargs):
                with model_request(target(provider, kwargs.get("model"))):
                    yield from method(provider, *args, **kwargs)
            return streamed

        @wraps(method)
        def blocking(provider, *args, **kwargs):
            with model_request(target(provider, kwargs.get("model"))):
                return method(provider, *args, **kwargs)
        return blocking

    return decorate
