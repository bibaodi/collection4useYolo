# 07 — Output directories and the local cache

Both behaviours were added on 2026-11-20/21. They are independent, but both
change where data lands and how often remote endpoints are called.

## 1. Per-run output directory

The default `--output-dir` is no longer `./output`. Each run creates a
timestamped directory next to the working directory:

```
results.yymmddThhMMss      e.g. results.261120T162035
```

* Format is `datetime.now().strftime("%y%m%dT%H%M%S")` — local time,
  2-digit year. Implemented in `config.default_output_dir()`.
* Resolution order: `--output-dir` → `output_dir` in the config file →
  generated timestamp. Nothing is reused between runs unless you pass a
  fixed `--output-dir`.
* `results.*/` is in `.gitignore`.
* The run prints the resolved path at the end (`output : …`).

## 2. SQLite cache for slow-changing data

### Why

Every run used to re-query reference endpoints even though the answer almost
never changes: list of managed sub-accounts, IAM users, API keys (and thus the
KeyId → owner map), product groups, model list and model prices. Those calls
cost time (and quota) on every invocation. Usage and bill queries
(`QueryTokenData`, `QueryItemBills`, `QueryProductConsume`,
`QueryProjectConsume`) are *not* cached — they must always be fresh.

### Storage

`ksyun_starflow/cache.py` — a small SQLite DB, one table:

```sql
cache_entries(
    scope, namespace, key,        -- primary key (scope, namespace, key)
    payload, content_hash,        -- canonical JSON + SHA-256
    fetched_at, expires_at        -- Unix seconds
)
```

Default location: `~/.cache/ksyun-starflow/ksyun_starflow.sqlite3`.

It is intentionally **not** inside the project: the repo may live on a gvfs
SMB share where SQLite / WAL fails. `_connect()` tries WAL, falls back to the
default journal, and if the filesystem rejects everything the cache disables
itself with a warning instead of aborting the run.

`scope = sha256(access_key + region + aicp_endpoint)[:16]`, so one DB file can
hold snapshots for several accounts without mixing them.

### Namespaces

| namespace | key | source |
|---|---|---|
| `accounts` | `managed` | `ListAccounts` |
| `users` | `iam` | `ListUsers` |
| `api_keys` | `list` | `DescribeApikeys` |
| `product_groups` | `list` | `ListProductGroups` |
| `models` | `list` | `DescribeModels` |
| `model_detail` | model id | `GetModelDetail` |

Only normalized rows / raw payloads that are JSON-serialisable are stored.
Failed fetches return `None` and are never cached.

### Freshness and change detection

* Fresh snapshot (`now < expires_at`) → returned, remote endpoint skipped.
* Stale/missing, or `--refresh-cache` → call remote, then hash the new payload
  and compare with `content_hash`:
  * same → keep the DB row, extend `expires_at`, log
    `cache: <ns>/<key> unchanged, reusing local snapshot`;
  * different → overwrite the row.
* `--cache-ttl 0` makes every run fetch remote and compare, which is the
  literal "fetch then reuse local if identical" mode — but it saves no API
  calls.
* Default TTL: `86400` s. Because the key list drives per-key usage queries, a
  newly created API key only appears in reports after the TTL expires or after
  `--refresh-cache` / `--no-cache`. Lower the TTL if keys are created often.

### Controls

| Control | Effect |
|---|---|
| `--cache-db FILE` / `KSYUN_CACHE_DB` / `cache_db` | DB location |
| `--cache-ttl SECONDS` / `KSYUN_CACHE_TTL` / `cache_ttl` | freshness window |
| `--no-cache` / `cache_enabled: false` / `KSYUN_CACHE_ENABLED=0` | pass-through, no reads or writes |
| `--refresh-cache` / `cache_refresh: true` / `KSYUN_CACHE_REFRESH=1` | force a remote re-fetch and update the snapshot |
| `--clear-cache` | delete entries for the current scope only |

Each run logs a summary line at INFO:
`cache: N hit(s), M miss(es), W write(s), U unchanged`. The redacted config in
`summary.json` gains `config.cache = {enabled, db, ttl_seconds}`.

### Tests

`tests/test_cache.py` covers round-trip, TTL expiry, unchanged/changed
payloads, scope isolation, failure non-caching, refresh, disabled pass-through
and scoped clear. `tests/test_e2e.py::test_reference_data_cached_between_runs`
runs the full CLI twice against the mock API and asserts:

* reference actions are called once across runs 1–2;
* usage actions are called every run;
* `accounts.csv`, `api_keys.csv`, `reconciled_daily.csv`, `token_usage.csv`
  are byte-identical;
* `--refresh-cache` and `--no-cache` each re-trigger every reference call.
