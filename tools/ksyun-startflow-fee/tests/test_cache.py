"""Tests for the local SQLite cache."""

from __future__ import annotations

from ksyun_starflow.cache import _MISSING, LocalCache, payload_hash


def test_put_get_roundtrip(tmp_path):
    with LocalCache(tmp_path / "cache.sqlite3", scope="s1") as cache:
        cache.put("accounts", "list", [{"account_id": "1"}])
        assert cache.get("accounts", "list") == [{"account_id": "1"}]
        assert cache.stats.writes == 1


def test_ttl_expiry(tmp_path):
    with LocalCache(tmp_path / "cache.sqlite3", scope="s1", ttl=0) as cache:
        cache.put("accounts", "list", [{"account_id": "1"}])
        assert cache.get("accounts", "list") is _MISSING


def test_unchanged_payload_reuses_local_snapshot(tmp_path):
    path = tmp_path / "cache.sqlite3"
    payload = [{"account_id": "1", "account_name": "a"}]
    with LocalCache(path, scope="s1") as cache:
        cache.put("accounts", "list", payload)
        returned = cache.put("accounts", "list", [dict(payload[0])])
        assert returned == payload
        assert cache.stats.unchanged == 1
        row = cache._conn.execute(
            "SELECT content_hash FROM cache_entries WHERE scope=? AND namespace=? AND key=?",
            ("s1", "accounts", "list"),
        ).fetchone()
        assert row["content_hash"] == payload_hash(payload)


def test_changed_payload_replaces_snapshot(tmp_path):
    with LocalCache(tmp_path / "cache.sqlite3", scope="s1") as cache:
        cache.put("accounts", "list", [{"account_id": "1"}])
        cache.put("accounts", "list", [{"account_id": "1"}, {"account_id": "2"}])
        assert len(cache.get("accounts", "list")) == 2
        assert cache.stats.writes == 2
        assert cache.stats.unchanged == 0


def test_scope_isolation(tmp_path):
    path = tmp_path / "cache.sqlite3"
    with LocalCache(path, scope="account-a") as cache:
        cache.put("accounts", "list", [{"account_id": "a"}])
    with LocalCache(path, scope="account-b") as cache:
        from ksyun_starflow.cache import _MISSING

        assert cache.get("accounts", "list") is _MISSING


def test_call_caches_success_and_skips_failure(tmp_path):
    calls = {"fetch": 0, "fail": 0}

    def fetch_ok():
        calls["fetch"] += 1
        return {"value": 1}

    def fetch_fail():
        calls["fail"] += 1
        return None

    with LocalCache(tmp_path / "cache.sqlite3", scope="s1") as cache:
        assert cache.call("ns", "ok", fetch_ok) == {"value": 1}
        assert cache.call("ns", "ok", fetch_ok) == {"value": 1}
        assert calls["fetch"] == 1

        assert cache.call("ns", "fail", fetch_fail) is None
        assert cache.call("ns", "fail", fetch_fail) is None
        assert calls["fail"] == 2


def test_refresh_forces_fetch(tmp_path):
    calls = {"n": 0}

    def fetch():
        calls["n"] += 1
        return calls["n"]

    path = tmp_path / "cache.sqlite3"
    with LocalCache(path, scope="s1") as cache:
        assert cache.call("ns", "k", fetch) == 1
        assert cache.call("ns", "k", fetch) == 1
    with LocalCache(path, scope="s1", refresh=True) as cache:
        assert cache.call("ns", "k", fetch) == 2


def test_disabled_cache_is_passthrough(tmp_path):
    calls = {"n": 0}

    def fetch():
        calls["n"] += 1
        return [1]

    with LocalCache(tmp_path / "cache.sqlite3", scope="s1", enabled=False) as cache:
        assert cache.call("ns", "k", fetch) == [1]
        assert cache.call("ns", "k", fetch) == [1]
        assert calls["n"] == 2
        assert not (tmp_path / "cache.sqlite3").exists()


def test_clear_removes_only_scope(tmp_path):
    path = tmp_path / "cache.sqlite3"
    with LocalCache(path, scope="s1") as cache:
        cache.put("accounts", "list", [{"account_id": "1"}])
    with LocalCache(path, scope="s2") as cache:
        cache.put("accounts", "list", [{"account_id": "2"}])
    with LocalCache(path, scope="s1") as cache:
        assert cache.clear() == 1
        from ksyun_starflow.cache import _MISSING

        assert cache.get("accounts", "list") is _MISSING
    with LocalCache(path, scope="s2") as cache:
        assert cache.get("accounts", "list") == [{"account_id": "2"}]
