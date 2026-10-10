"""chg-paths: keychain references in config, ``secrets migrate``, chat dir."""

from __future__ import annotations

import os
import stat
import tomllib
from pathlib import Path
from typing import Any

import pytest

from codeagents.core import secrets
from codeagents.core.config import ProviderConfig
from codeagents.core.secret_migration import (
    find_secrets,
    is_secret_key,
    migrate_secrets,
    rewrite_values,
)
from codeagents.stores import chat as chat_store
from codeagents.tools import web


def test_parse_keychain_ref() -> None:
    assert secrets.parse_keychain_ref("keychain:codeagents/gigachat.auth_key") == (
        "codeagents",
        "gigachat.auth_key",
    )
    assert secrets.parse_keychain_ref("keychain:svc") == ("svc", None)
    assert secrets.parse_keychain_ref("keychain:") is None
    assert secrets.parse_keychain_ref("plain-key") is None
    assert secrets.parse_keychain_ref(None) is None
    assert secrets.keychain_ref("svc", "a.b") == "keychain:svc/a.b"


def test_resolve_secret_ref_reads_keychain(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str | None]] = []

    def fake_read(service: str, account: str | None = None) -> str | None:
        calls.append((service, account))
        return "s3cret" if account == "ollama.api_key" else None

    monkeypatch.setattr(secrets, "read_keychain_secret", fake_read)
    assert secrets.resolve_secret_ref("keychain:codeagents/ollama.api_key") == "s3cret"
    assert secrets.resolve_secret_ref("keychain:codeagents/missing") is None
    assert secrets.resolve_secret_ref("literal") == "literal"
    assert calls == [("codeagents", "ollama.api_key"), ("codeagents", "missing")]


def test_web_config_value_resolves_keychain_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "local.toml").write_text(
        '[ollama]\napi_key = "keychain:codeagents/ollama.api_key"\n'
        '[yandex_search]\napi_key = "keychain:codeagents/gone"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(web, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(web, "_LOCAL_CONFIG_CACHE", None)
    monkeypatch.setattr(
        secrets,
        "read_keychain_secret",
        lambda service, account=None: "from-keychain" if account == "ollama.api_key" else None,
    )
    monkeypatch.setenv("YANDEX_TEST_KEY", "from-env")
    assert web._config_value("ollama", "api_key") == "from-keychain"
    # A dangling reference falls back to the env var instead of leaking the ref.
    assert web._config_value("yandex_search", "api_key", "YANDEX_TEST_KEY") == "from-env"


def test_provider_inline_api_key_may_be_a_keychain_ref(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        secrets, "read_keychain_secret", lambda service, account=None: f"{service}:{account}"
    )
    cfg = ProviderConfig(id="x", api_key="keychain:svc/acct")
    assert cfg.resolve_api_key() == "svc:acct"
    assert cfg.key_source == "keychain"
    assert ProviderConfig(id="y", api_key="dummy").key_source == "inline"


def test_is_secret_key() -> None:
    for key in ("api_key", "client_secret", "auth_key", "access_token", "bearer_token", "password"):
        assert is_secret_key(key), key
    for key in ("client_id", "folder_id", "auth", "scope", "base_url", "verify_ssl_certs", "model"):
        assert not is_secret_key(key), key


_SAMPLE = """\
# Local secrets — do not commit.
[gigachat]
client_id = "id-123"
client_secret = "cs-456"   # rotated in May
auth_key = 'YWJj+/=='
verify_ssl_certs = false

[yandex_search]
api_key = "yk-789"
folder_id = "b1g"

[ollama]
api_key = "keychain:codeagents/ollama.api_key"

[web]
brave_api_key = ""
"""


def test_find_secrets_skips_refs_placeholders_and_ids() -> None:
    found, refs = find_secrets(tomllib.loads(_SAMPLE))
    assert [e.account for e in found] == [
        "gigachat.client_secret",
        "gigachat.auth_key",
        "yandex_search.api_key",
    ]
    assert refs == ["ollama.api_key"]


def test_rewrite_values_keeps_comments_and_layout() -> None:
    new, done = rewrite_values(
        _SAMPLE,
        {("gigachat", "client_secret"): "keychain:codeagents/gigachat.client_secret"},
    )
    assert done == {("gigachat", "client_secret")}
    assert 'client_secret = "keychain:codeagents/gigachat.client_secret"   # rotated in May' in new
    assert new.replace(
        'client_secret = "keychain:codeagents/gigachat.client_secret"', 'client_secret = "cs-456"'
    ) == _SAMPLE


def test_migrate_dry_run_changes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "local.toml"
    path.write_text(_SAMPLE, encoding="utf-8")

    def boom(*_a: Any) -> bool:
        raise AssertionError("dry run must not touch the Keychain")

    report = migrate_secrets(path, dry_run=True, write_secret=boom, read_secret=boom)
    assert len(report.planned) == 3
    assert report.insecure_tls == ["gigachat.verify_ssl_certs"]
    assert path.read_text(encoding="utf-8") == _SAMPLE


def test_migrate_moves_keys_and_rewrites_refs(tmp_path: Path) -> None:
    path = tmp_path / "local.toml"
    path.write_text(_SAMPLE, encoding="utf-8")
    os.chmod(path, 0o600)
    store: dict[tuple[str, str], str] = {}

    def write(service: str, account: str, secret: str) -> bool:
        store[(service, account)] = secret
        return True

    report = migrate_secrets(
        path,
        write_secret=write,
        read_secret=lambda service, account=None: store.get((service, account or "")),
    )
    assert not report.failed
    assert store == {
        ("codeagents", "gigachat.client_secret"): "cs-456",
        ("codeagents", "gigachat.auth_key"): "YWJj+/==",
        ("codeagents", "yandex_search.api_key"): "yk-789",
    }
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    assert raw["gigachat"]["client_secret"] == "keychain:codeagents/gigachat.client_secret"
    assert raw["gigachat"]["auth_key"] == "keychain:codeagents/gigachat.auth_key"
    assert raw["yandex_search"]["api_key"] == "keychain:codeagents/yandex_search.api_key"
    assert raw["gigachat"]["client_id"] == "id-123"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert "cs-456" not in path.read_text(encoding="utf-8")


def test_migrate_keeps_plaintext_when_keychain_write_fails(tmp_path: Path) -> None:
    path = tmp_path / "local.toml"
    path.write_text(_SAMPLE, encoding="utf-8")
    report = migrate_secrets(
        path,
        write_secret=lambda *_a: False,
        read_secret=lambda *_a: None,
    )
    assert len(report.failed) == 3
    assert path.read_text(encoding="utf-8") == _SAMPLE


def test_write_keychain_secret_uses_stdin_not_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class Done:
        returncode = 0

    def fake_run(argv: list[str], **kwargs: Any) -> Done:
        seen["argv"] = argv
        seen["input"] = kwargs.get("input")
        return Done()

    monkeypatch.setattr(secrets.sys, "platform", "darwin")
    monkeypatch.setattr(secrets.subprocess, "run", fake_run)
    assert secrets.write_keychain_secret("codeagents", "a.b", "s3cret")
    assert seen["argv"] == ["security", "-i"]
    assert "s3cret" not in " ".join(seen["argv"])
    assert '-w "s3cret"' in seen["input"]
    with pytest.raises(ValueError):
        secrets.write_keychain_secret("codeagents", "a.b", 'bad"quote')


def test_default_chats_dir_follows_project_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CODEAGENTS_CHATS_DIR", raising=False)
    repo = Path(chat_store.__file__).resolve().parents[3]
    assert chat_store.default_chats_dir() == (repo / ".codeagents" / "chats").resolve()
    monkeypatch.setenv("CODEAGENTS_CHATS_DIR", "/tmp/elsewhere-chats")
    assert chat_store.default_chats_dir() == Path("/tmp/elsewhere-chats").resolve()


def test_unverified_tls_is_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    web._UNVERIFIED_TLS_WARNED.discard("corp.example")
    with caplog.at_level("WARNING", logger="codeagents.tools.web"):
        web._warn_unverified_tls("https://corp.example/api")
        web._warn_unverified_tls("https://corp.example/other")
    hits = [r for r in caplog.records if "verification is OFF" in r.getMessage()]
    assert len(hits) == 1
