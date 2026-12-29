"""Local SQLite cache for slow-changing OpenAPI data.

Accounts, IAM users, API keys and model pricing barely change between runs,
yet every run re-fetches them.  This module keeps a small local snapshot and
only calls the remote API again when the snapshot is older than the
configured TTL (or when ``--refresh-cache`` is given).  Each new remote
payload is fingerprinted: when the content is identical to the stored
snapshot, the local copy is kept and reused, so report output is byte-stable
across runs.

The cache is scoped by credentials and region so that a cache file cannot
leak data between accounts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

log = logging.getLogger(__name__)

T = TypeVar("T")

_MISSING = object()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache_entries (
    scope        TEXT NOT NULL,
    namespace    TEXT NOT NULL,
    key          TEXT NOT NULL,
    payload      TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    fetched_at   REAL NOT NULL,
    expires_at   REAL NOT NULL,
    PRIMARY KEY (scope, namespace, key)
);
CREATE INDEX IF NOT EXISTS idx_cache_expiry
    ON cache_entries (scope, namespace, expires_at);
"""


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0
    unchanged: int = 0


def payload_hash(payload: Any) -> str:
    """Stable fingerprint of a JSON-serialisable payload."""
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class LocalCache:
    """SQLite cache; a disabled instance is a transparent pass-through."""

    def __init__(
        self,
        path: Path | str,
        *,
        scope: str = "default",
        ttl: float = 86400.0,
        enabled: bool = True,
        refresh: bool = False,
    ) -> None:
        self.path = Path(path).expanduser()
        self.scope = scope
        self.ttl = float(ttl)
        self.enabled = bool(enabled)
        self.refresh = bool(refresh)
        self.stats = CacheStats()
        self._failed = False
        self._conn: sqlite3.Connection | None = None
        if self.enabled:
            self._connect()

    # -- connection -------------------------------------------------------
    def _connect(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.path, timeout=10.0)
            self._conn.row_factory = sqlite3.Row
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.Error:
                # Network filesystems (gvfs/SMB) reject WAL; the rollback
                # journal still works and the cache remains usable.
                log.debug("WAL unavailable for %s; using default journal", self.path)
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
        except (OSError, sqlite3.Error) as exc:
            log.warning("cache disabled (%s): %s", self.path, exc)
            self._conn = None
            self.enabled = False

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def __enter__(self) -> "LocalCache":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass

    # -- basic operations -------------------------------------------------
    def get(self, namespace: str, key: str, *, ttl: float | None = None) -> Any:
        """Return a fresh cached payload, or ``_MISSING``."""
        if not self.enabled or self._conn is None:
            return _MISSING
        ttl = self.ttl if ttl is None else float(ttl)
        row = self._conn.execute(
            "SELECT payload, expires_at FROM cache_entries "
            "WHERE scope=? AND namespace=? AND key=?",
            (self.scope, namespace, key),
        ).fetchone()
        if row is None:
            return _MISSING
        if row["expires_at"] <= time.time():
            log.debug("cache stale %s/%s", namespace, key)
            return _MISSING
        try:
            return json.loads(row["payload"])
        except (TypeError, ValueError):
            log.warning("cache entry %s/%s is corrupt; ignoring", namespace, key)
            return _MISSING

    def put(self, namespace: str, key: str, payload: Any, *, ttl: float | None = None) -> Any:
        """Store ``payload`` unless it matches the existing snapshot.

        When the remote content is unchanged, the payload already in the DB is
        returned (and its expiry refreshed) so downstream reports keep coming
        from the local snapshot.
        """
        if not self.enabled or self._conn is None:
            return payload
        ttl = self.ttl if ttl is None else float(ttl)
        digest = payload_hash(payload)
        now = time.time()
        expires_at = now + ttl
        row = self._conn.execute(
            "SELECT payload, content_hash FROM cache_entries "
            "WHERE scope=? AND namespace=? AND key=?",
            (self.scope, namespace, key),
        ).fetchone()

        if row is not None and row["content_hash"] == digest:
            self._conn.execute(
                "UPDATE cache_entries SET fetched_at=?, expires_at=? "
                "WHERE scope=? AND namespace=? AND key=?",
                (now, expires_at, self.scope, namespace, key),
            )
            self._conn.commit()
            self.stats.unchanged += 1
            log.info("cache: %s/%s unchanged, reusing local snapshot", namespace, key)
            try:
                return json.loads(row["payload"])
            except (TypeError, ValueError):
                return payload

        self._conn.execute(
            "INSERT INTO cache_entries "
            "(scope, namespace, key, payload, content_hash, fetched_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(scope, namespace, key) DO UPDATE SET "
            "payload=excluded.payload, content_hash=excluded.content_hash, "
            "fetched_at=excluded.fetched_at, expires_at=excluded.expires_at",
            (
                self.scope,
                namespace,
                key,
                json.dumps(payload, ensure_ascii=False, default=str),
                digest,
                now,
                expires_at,
            ),
        )
        self._conn.commit()
        self.stats.writes += 1
        log.info("cache: stored %s/%s (%d bytes)", namespace, key, len(json.dumps(payload, default=str)))
        return payload

    # -- high level -------------------------------------------------------
    def call(
        self,
        namespace: str,
        key: str,
        fetch: Callable[[], T | None],
        *,
        ttl: float | None = None,
    ) -> T | None:
        """Return cached data, or call ``fetch`` and cache its result.

        ``fetch`` returning ``None`` means the remote lookup failed; failures
        are never cached.
        """
        if not self.enabled:
            return fetch()
        if not self.refresh:
            cached = self.get(namespace, key, ttl=ttl)
            if cached is not _MISSING:
                self.stats.hits += 1
                log.info("cache: hit %s/%s (local snapshot)", namespace, key)
                return cached  # type: ignore[return-value]

        payload = fetch()
        if payload is None:
            return None
        self.stats.misses += 1
        return self.put(namespace, key, payload, ttl=ttl)  # type: ignore[return-value]

    def clear(self) -> int:
        """Remove every entry for this scope; returns rows deleted."""
        if not self.enabled or self._conn is None:
            return 0
        cursor = self._conn.execute(
            "DELETE FROM cache_entries WHERE scope=?", (self.scope,)
        )
        self._conn.commit()
        return cursor.rowcount

    def summary(self) -> str:
        stats = self.stats
        return (
            f"cache: {stats.hits} hit(s), {stats.misses} miss(es), "
            f"{stats.writes} write(s), {stats.unchanged} unchanged"
        )
