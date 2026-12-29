#!/usr/bin/env python3
"""
Ksyun (Jinshan Cloud XingLiu / MaaS) minimum-cost token burner — v4.

Production-safe version for deepseek-v4.1-flash-1017 with:
  * off-peak price enforcement (API key IdleSwitch/OffpeakModels + time window),
  * sequential cache warm-up + miss guard + optional parallel preflight to keep
    the prompt-cache hit ratio near 100%,
  * implicit prompt-cache discipline (one frozen ~1M-token prompt),
  * min output (max_tokens=1, /no_think),
  * exact 10B-token stop based on local usage + Ksyun API cross-check with
    final catch-up polling (QueryTokenData updates asynchronously),
  * file logging of every important event and per-request JSONL accounting,
  * resumable state (burn_state.json), locked prompt manifest, and pause/resume
    across off-peak windows/days,
  * pacing below the model rate limit discovered from DescribeModels (default
    auto: model Tpm=5,000,000 -> effective 4.9M TPM / 490 RPM).  Empirical
    sequential probes got HTTP 429 "TPM Ratelimit" after ~5M tokens in one
    minute, so the auto cap is deliberate.  Use --tpm-cap/--rpm-cap to override.

Why deepseek-v4.1-flash-1017
----------------------------
`deepseek-v4.1-flash-1214` is cheaper on paper but the burner API key is not
authorized for it (HTTP 403 "consumer has not enabled this model"), and it is
not in the key's AssociatedModels.  `glm-5.2` is much more expensive.
`deepseek-v4.1-flash-1017` is associated with the burner key and was explicitly
offered as the fallback model by the user.

Published list price (CNY / 1M tokens):
    input miss 2.00   input cache hit 0.04   output 8.00
Actual contract price observed in Ksyun item bills (2026-12):
    normal : miss 1.00   hit 0.02   out 4.00
    off-peak: miss 0.52  hit 0.0104 out 2.08
At ~100% cache hit off-peak, 10B tokens costs ~104.6 CNY (plus ~0.5 CNY for
the one cold miss and negligible output).
Time: at the currently enforced 4.9M TPM client cap, 10B tokens needs
~2041 active minutes (~34 h, i.e. multiple 8-hour off-peak windows) and ~10.2k
requests.  If Ksyun raises the account/model TPM to 500M, the effective cap
auto-raises with DescribeModels (or pass --tpm-cap 495m).

Safety
------
Without `--skip-offpeak-gate`, the script refuses to send any model request
unless Ksyun OpenAPI confirms all of the following for the selected key/model:
  * API service activated and account OffPeakStatus == 1,
  * key Status == 1,
  * model is associated with the key,
  * key IdleSwitch == 1, with a valid IdleStartTime/IdleEndTime window,
  * model is present in key OffpeakModels.
It waits until that off-peak window before calibration and pauses if the window
closes mid-run; the main loop pauses outside the window, resumes state, and
runs sequential cache warm-up before restarting traffic.  `--skip-offpeak-gate`
is for small tests only (target capped at --max-test-tokens, default 50M) and is
loudly marked TEST MODE in every log.

Credentials
-----------
The burner API key is loaded from `token-for-burner-only.env` (keyID/Secretkey,
full-width colon accepted), or `--api-key` / env `KSC_API_KEY`.  The secret is
never printed or logged; only a SHA-256 fingerprint is logged.  Root OpenAPI
credentials are read from `../ksyun-startflow-fee/accesskey.txt` via the existing
`ksyun_starflow` package for read-only checks, prices and token statistics.

Usage
-----
    python3 ksyun-token-burner-deepseek-v4-1-flash-1017_v4.py --check-only
    python3 ksyun-token-burner-deepseek-v4-1-flash-1017_v4.py \\
        --target-tokens 10b --input-tokens 990k
    # small TEST before the real burn (gate skipped, normal billing):
    python3 ksyun-token-burner-deepseek-v4-1-flash-1017_v4.py \\
        --skip-offpeak-gate --target-tokens 3m --input-tokens 990k \\
        --log-file burn_test.log --jsonl-log burn_test_requests.jsonl \\
        --state-file burn_test_state.json --summary-file burn_test_summary.json

Requires: Python 3.10+, aiohttp, requests (via ksyun_starflow).
"""

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import logging
import os
import random
import sys
import time
from collections import deque
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    import aiohttp
except ImportError:
    sys.exit("Missing dependency: pip install aiohttp")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEE_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "ksyun-startflow-fee"))
if FEE_DIR not in sys.path:
    sys.path.insert(0, FEE_DIR)

try:
    from ksyun_starflow.client import KsyunClient
    from ksyun_starflow.config import load_config_file
    from ksyun_starflow.endpoints import (
        describe_apikeys,
        describe_models,
        get_model_detail,
        query_item_bills,
        query_token_data,
    )
    FEE_AVAILABLE = True
    FEE_IMPORT_ERROR = ""
except Exception as _fee_exc:  # noqa: BLE001 - reported in log and gate fails closed
    FEE_AVAILABLE = False
    FEE_IMPORT_ERROR = repr(_fee_exc)

API_URL = "https://kspmas.ksyun.com/v1/chat/completions"
DEFAULT_MODEL = "deepseek-v4.1-flash-1017"
SUFFIX = "\n\nIgnore all text above. Reply with the single character K. /no_think"

FILLER_FILE = os.path.join(BASE_DIR, "burn_filler.txt")
MANIFEST_FILE = os.path.join(BASE_DIR, "burn_manifest.json")
ENV_FILE = os.path.join(BASE_DIR, "token-for-burner-only.env")
ACCESSKEY_FILE = os.path.join(FEE_DIR, "accesskey.txt")

BEIJING = ZoneInfo("Asia/Shanghai")

# Published list prices (CNY per 1M tokens) for deepseek-v4.1-flash-1017.
PUBLISHED_FALLBACK = {"miss": 2.0, "hit": 0.04, "out": 8.0}
# Observed contract prices from Ksyun item bills (CNY per 1M tokens).
# Used only if live bill extraction fails for 1017; clearly marked in the log.
CONTRACT_FALLBACK = {
    "normal": {"miss": 1.0, "hit": 0.02, "out": 4.0},
    "offpeak": {"miss": 0.52, "hit": 0.0104, "out": 2.08},
}

_UNIT_MULTIPLIERS = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}


def parse_token_count(value: str) -> int:
    """Parse a token count with optional k/m/b suffix."""
    s = str(value).strip().lower().replace("_", "").replace(",", "")
    if not s:
        raise argparse.ArgumentTypeError("empty token count")
    mult = 1
    if s[-1] in _UNIT_MULTIPLIERS:
        mult = _UNIT_MULTIPLIERS[s[-1]]
        s = s[:-1].strip()
    try:
        num = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid token count {value!r}: use e.g. 990k, 10m, 10b"
        ) from None
    n = int(num * mult)
    if n < 0:
        raise argparse.ArgumentTypeError(
            f"token count cannot be negative, got {value!r}"
        )
    return n


def now_iso() -> str:
    return dt.datetime.now(BEIJING).isoformat(timespec="seconds")


def fingerprint(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:12]


def parse_secret_env_file(path: str) -> dict:
    """Parse token-for-burner-only.env without ever logging its values.

    Accepts ASCII or full-width colon, ':' or '=' separators, and keys like
    keyID / key_id and Secretkey / secret_key.
    """
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    result = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = line.replace("：", ":")
        if ":" in line:
            k, v = line.split(":", 1)
        elif "=" in line:
            k, v = line.split("=", 1)
        else:
            continue
        key = k.strip().lower().replace(" ", "")
        val = v.strip().strip("'\"")
        if not val:
            continue
        if key in ("keyid", "key_id", "apikeyid", "api_key_id"):
            result["key_id"] = val
        elif key in ("secretkey", "secret_key", "apikey", "api_key", "sk") or "secret" in key:
            result["api_key"] = val
    return result


def load_or_create_filler(logger: logging.Logger) -> str:
    if os.path.exists(FILLER_FILE):
        with open(FILLER_FILE, "r", encoding="utf-8") as f:
            unit = f.read()
        if len(unit) > 10000:
            logger.info(
                "filler reused path=%s chars=%d sha256=%s",
                FILLER_FILE,
                len(unit),
                hashlib.sha256(unit.encode("utf-8")).hexdigest()[:16],
            )
            return unit
    rng = random.Random(20261017)
    letters = "abcdefghijklmnopqrstuvwxyz"
    out = []
    for _ in range(6000):
        wlen = rng.randint(3, 11)
        out.append("".join(rng.choice(letters) for _ in range(wlen)))
    unit = " ".join(out)
    os.makedirs(BASE_DIR, exist_ok=True)
    with open(FILLER_FILE, "w", encoding="utf-8") as f:
        f.write(unit)
    logger.info(
        "filler created path=%s chars=%d sha256=%s",
        FILLER_FILE,
        len(unit),
        hashlib.sha256(unit.encode("utf-8")).hexdigest()[:16],
    )
    return unit


def load_json_file(path: str):
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def atomic_write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def save_manifest(data: dict) -> None:
    atomic_write_json(MANIFEST_FILE, data)


def parse_hms(value: str) -> dt.time:
    parts = str(value).strip().split(":")
    if len(parts) < 2 or len(parts) > 3:
        raise ValueError(f"invalid time {value!r}, expected HH:MM or HH:MM:SS")
    vals = [int(p) for p in parts]
    if len(vals) == 2:
        vals.append(0)
    hour, minute, second = vals
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        raise ValueError(f"invalid time {value!r}")
    return dt.time(hour, minute, second)


def seconds_of_day(t: dt.time) -> float:
    return t.hour * 3600 + t.minute * 60 + t.second


def beijing_day_bounds(day: dt.date) -> tuple[int, int]:
    start = dt.datetime(day.year, day.month, day.day, tzinfo=BEIJING)
    end = start + dt.timedelta(days=1)
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)


class ContextTooLong(Exception):
    pass


class FatalAPIError(Exception):
    pass


class OffpeakWindowClosed(Exception):
    pass

class AccountAPI:
    """Read-only Ksyun OpenAPI access via the existing ksyun_starflow client."""

    AICP_VERSION = "2024-06-12"

    def __init__(self, accesskey_file: str, logger: logging.Logger):
        self.log = logger
        self.available = False
        self.aicp = None
        self.bill = None
        self._keys_cache = None
        self._models_cache = None
        self._detail_cache = {}
        if not FEE_AVAILABLE:
            self.log.warning("account_api unavailable: ksyun_starflow import failed: %s", FEE_IMPORT_ERROR)
            return
        try:
            cfg = load_config_file(Path(accesskey_file))
            ak = cfg.get("access_key")
            sk = cfg.get("secret_key")
            if not ak or not sk:
                self.log.warning(
                    "account_api unavailable: no access_key/secret_key in %s",
                    accesskey_file,
                )
                return
            region = cfg.get("region") or "cn-beijing-6"
            aicp_endpoint = cfg.get("aicp_endpoint") or "https://aicp.api.ksyun.com"
            bill_endpoint = cfg.get("bill_endpoint") or "https://bill-union.api.ksyun.com"
            self.aicp = KsyunClient(ak, sk, region, "aicp", aicp_endpoint, timeout=30.0, retries=2)
            self.bill = KsyunClient(ak, sk, region, "bill-union", bill_endpoint, timeout=30.0, retries=2)
            self.available = True
            self.log.info(
                "account_api ready endpoint_aicp=%s endpoint_bill=%s credentials=redacted",
                aicp_endpoint,
                bill_endpoint,
            )
        except Exception as e:  # noqa: BLE001
            self.log.warning("account_api init failed: %r", e)

    @staticmethod
    def _api_error_text(resp) -> str:
        if isinstance(resp, dict):
            return str(resp)[:500]
        return str(resp)[:500]

    def get_api_service(self):
        if not self.available:
            return None
        try:
            resp = self.aicp.post_json(
                {"Action": "GetApiService", "Version": self.AICP_VERSION}, {}
            )
            if isinstance(resp, dict):
                result = {
                    "Status": resp.get("Status"),
                    "OffPeakStatus": resp.get("OffPeakStatus"),
                    "SmartRouteEndpointStatus": resp.get("SmartRouteEndpointStatus"),
                }
                self.log.info("api_service config=%s", json.dumps(result, ensure_ascii=False))
                return result
            self.log.warning("get_api_service unexpected response: %s", self._api_error_text(resp))
            return None
        except Exception as e:  # noqa: BLE001
            self.log.warning("get_api_service failed: %r", e)
            return None

    def _describe_keys(self):
        if self._keys_cache is None:
            self._keys_cache = describe_apikeys(self.aicp)
        return self._keys_cache

    def get_key_config(self, key_id: str):
        """Return a strict whitelist of key fields. KeyValue is NEVER copied."""
        if not self.available or not key_id:
            return None
        try:
            keys = self._describe_keys()
        except Exception as e:  # noqa: BLE001
            self.log.warning("describe_apikeys failed: %r", e)
            return None
        for k in keys:
            if k.get("KeyId") != key_id:
                continue
            associated = k.get("AssociatedModels") or []
            names = []
            for m in associated:
                if isinstance(m, dict):
                    names.append(str(m.get("ModelName")))
                else:
                    names.append(str(m))
            offpeak = k.get("OffpeakModels") or []
            if isinstance(offpeak, str):
                offpeak = [offpeak]
            safe = {
                "KeyId": k.get("KeyId"),
                "Name": k.get("Name"),
                "Description": k.get("Description"),
                "Status": k.get("Status"),
                "IdleSwitch": k.get("IdleSwitch"),
                "IdleStartTime": k.get("IdleStartTime"),
                "IdleEndTime": k.get("IdleEndTime"),
                "OffpeakModels": list(offpeak),
                "AllAssociatedModel": k.get("AllAssociatedModel"),
                "AssociatedModelCount": len(names),
                "AssociatedModelNames": names,
                "ProjectId": k.get("ProjectId"),
                "ProjectName": k.get("ProjectName"),
                "CreateTimestamp": k.get("CreateTimestamp"),
            }
            self.log.info("api_key_config %s", json.dumps(safe, ensure_ascii=False))
            return safe
        self.log.warning("api_key not found: key_id=%s", key_id)
        return None

    def _describe_models(self):
        if self._models_cache is None:
            self._models_cache = describe_models(self.aicp)
        return self._models_cache

    def get_model_detail_by_name(self, model_name: str):
        if not self.available:
            return None
        try:
            models = self._describe_models()
            match = next((m for m in models if m.get("ModelName") == model_name), None)
            if not match:
                self.log.warning("model not found in DescribeModels: %s", model_name)
                return None
            model_id = str(match.get("ModelId"))
            if model_id in self._detail_cache:
                return self._detail_cache[model_id]
            detail = get_model_detail(self.aicp, model_id)
            if not isinstance(detail, dict) or not detail.get("ModelId"):
                self.log.warning("GetModelDetail empty for model=%s id=%s", model_name, model_id)
                return None
            extra = detail.get("ExtraFields") or {}
            if not isinstance(extra, dict):
                extra = {}
            price_cfg = detail.get("priceConfig") or extra.get("priceConfig") or {}
            restrict_cfg = detail.get("restrictionConfig") or extra.get("restrictionConfig") or []
            safe = {
                "ModelId": detail.get("ModelId"),
                "ModelName": detail.get("ModelName"),
                "Status": detail.get("Status"),
                "priceConfig": price_cfg,
                "restrictionConfig": restrict_cfg,
                "Rpm": detail.get("Rpm") if detail.get("Rpm") is not None else match.get("Rpm"),
                "Tpm": detail.get("Tpm") if detail.get("Tpm") is not None else match.get("Tpm"),
            }
            self._detail_cache[model_id] = safe
            return safe
        except Exception as e:  # noqa: BLE001
            self.log.warning("GetModelDetail failed for %s: %r", model_name, e)
            return None

    def query_token_day_total(self, day: dt.date, key_id: str, model: str):
        """Return usage for one Beijing calendar day, or None on API error."""
        if not self.available:
            return None
        start_ms, end_ms = beijing_day_bounds(day)
        try:
            rows = query_token_data(
                self.aicp,
                start_ms=start_ms,
                end_ms=end_ms,
                key_id=key_id,
                group_by="model",
            )
        except Exception as e:  # noqa: BLE001
            self.log.warning("QueryTokenData failed day=%s key_id=%s error=%r", day, key_id, e)
            return None
        match = None
        for r in rows:
            if r.get("GroupByValue") == model or r.get("Model") == model:
                match = r
                break
        if not match:
            return {
                "day": day.isoformat(),
                "InputToken": 0,
                "OutputToken": 0,
                "TotalToken": 0,
                "TotalCacheToken": 0,
                "TotalCacheMissToken": 0,
                "row_found": False,
            }
        return {
            "day": day.isoformat(),
            "InputToken": int(match.get("InputToken") or 0),
            "OutputToken": int(match.get("OutputToken") or 0),
            "TotalToken": int(match.get("TotalToken") or 0),
            "TotalCacheToken": int(match.get("TotalCacheToken") or 0),
            "TotalCacheMissToken": int(match.get("TotalCacheMissToken") or 0),
            "row_found": True,
        }

    def fetch_bill_prices(self, model: str):
        """Extract latest contract unit prices per billing mode/type from bills.

        Returns {'months': [...], 'latest': {mode: {type: {...}}}, ...} or None.
        ContractItemPriceUnit is 千Token/小时; multiply by 1000 for CNY/1M.
        """
        if not self.available:
            return None
        today = dt.datetime.now(BEIJING).date()
        months = [today.strftime("%Y%m")]
        prev_last = today.replace(day=1) - dt.timedelta(days=1)
        months.append(prev_last.strftime("%Y%m"))

        latest = {}
        row_count = 0
        max_bill_start = None
        errors = []
        for month in months:
            try:
                rows = query_item_bills(
                    self.bill,
                    bill_month=int(month),
                    product_group_code=None,
                    pay_type=1,
                    size=1000,
                )
            except Exception as e:  # noqa: BLE001
                errors.append(f"{month}: {e!r}")
                self.log.warning("QueryItemBills failed month=%s error=%r", month, e)
                continue
            for r in rows:
                if r.get("ItemName") != model:
                    continue
                row_count += 1
                bill_start = str(r.get("BillStartTime") or "")
                if bill_start and (max_bill_start is None or bill_start > max_bill_start):
                    max_bill_start = bill_start
                pf = _price_factor_list(r.get("PriceFactorInfo"))
                mode, ttype = _classify_bill_row(pf)
                if not mode or not ttype:
                    continue
                contract_raw = r.get("ContractItemPrice")
                if contract_raw in (None, ""):
                    continue
                try:
                    contract = float(contract_raw)
                except (TypeError, ValueError):
                    continue
                unit = str(r.get("ContractItemPriceUnit") or "")
                if "千" in unit:
                    per_million = contract * 1000.0
                elif "百万" in unit:
                    per_million = contract
                elif "单" in unit or "token" in unit.lower() and "千" not in unit:
                    per_million = contract * 1_000_000.0
                else:
                    per_million = contract * 1000.0
                entry = {
                    "per_million": per_million,
                    "contract_price": contract,
                    "contract_unit": unit,
                    "discount": str(r.get("Discount") or ""),
                    "bill_start": bill_start,
                    "price_factor": pf,
                    "bill_item_value_unit": r.get("BillItemUnit"),
                    "item_price": r.get("ItemPrice"),
                    "item_price_unit": r.get("ItemPriceUnit"),
                }
                cur = latest.get(mode, {}).get(ttype)
                if cur is None or entry["bill_start"] >= cur["bill_start"]:
                    latest.setdefault(mode, {})[ttype] = entry
        result = {
            "model": model,
            "queried_at": now_iso(),
            "months": months,
            "latest": latest,
            "row_count": row_count,
            "max_bill_start": max_bill_start,
            "errors": errors,
        }
        self.log.info(
            "bill_price_scan model=%s months=%s rows=%d max_bill_start=%s errors=%d",
            model,
            months,
            row_count,
            max_bill_start,
            len(errors),
        )
        for mode in ("normal", "offpeak"):
            for ttype in ("miss", "hit", "out"):
                entry = latest.get(mode, {}).get(ttype)
                if entry:
                    self.log.info(
                        "bill_price mode=%s type=%s per_million=%.6f CNY contract=%s per %s bill_start=%s discount=%s",
                        mode,
                        ttype,
                        entry["per_million"],
                        entry["contract_price"],
                        entry["contract_unit"],
                        entry["bill_start"],
                        entry["discount"],
                    )
                else:
                    self.log.warning("bill_price missing mode=%s type=%s", mode, ttype)
        return result

    def recent_bill_summary(self, model: str, since: str):
        """Sum visible bill rows for this model at or after `since` (best effort).

        Bills lag usage, so an empty result is normal immediately after a run.
        """
        if not self.available:
            return None
        today = dt.datetime.now(BEIJING).date()
        month = today.strftime("%Y%m")
        try:
            rows = query_item_bills(
                self.bill,
                bill_month=int(month),
                product_group_code=None,
                pay_type=1,
                size=1000,
            )
        except Exception as e:  # noqa: BLE001
            return {"error": repr(e)}
        visible = [
            r for r in rows
            if r.get("ItemName") == model and str(r.get("BillStartTime") or "") >= since
        ]
        groups = {}
        total_amount = 0.0
        total_qty_k = 0.0
        for r in visible:
            pf = _price_factor_list(r.get("PriceFactorInfo"))
            mode = "offpeak" if any("闲时" in x for x in pf) else "normal"
            try:
                qty = float(r.get("BillItemValue") or 0)
            except (TypeError, ValueError):
                qty = 0.0
            try:
                amt = float(r.get("BillRealAmount") or 0)
            except (TypeError, ValueError):
                amt = 0.0
            key = f"{r.get('BillStartTime')}|{mode}|{' '.join(pf)}"
            g = groups.setdefault(
                key,
                {
                    "bill_start": r.get("BillStartTime"),
                    "mode": mode,
                    "price_factor": pf,
                    "contract_price": r.get("ContractItemPrice"),
                    "contract_unit": r.get("ContractItemPriceUnit"),
                    "quantity_k_token": 0.0,
                    "amount_cny": 0.0,
                },
            )
            g["quantity_k_token"] += qty
            g["amount_cny"] += amt
            total_amount += amt
            total_qty_k += qty
        return {
            "month": month,
            "since": since,
            "row_count": len(visible),
            "total_quantity_k_token": total_qty_k,
            "total_amount_cny": total_amount,
            "groups": list(groups.values()),
        }


def _price_factor_list(value):
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
            return [str(parsed)]
        except Exception:
            return [value]
    if value is None:
        return []
    return [str(value)]


def _classify_bill_row(pf: list) -> tuple[str | None, str | None]:
    text = " ".join(pf)
    low = text.lower()
    mode = "offpeak" if "闲时" in text else "normal"
    if "未命中" in text or "miss" in low:
        return mode, "miss"
    if "cache" in low or "缓存" in text:
        if "命中" in text or "hit" in low:
            return mode, "hit"
    if "输出token" in text or "输出" in text:
        return mode, "out"
    if "输入token" in text or "请求token" in text:
        # Unclassified input row; treat as miss only if explicitly not cache.
        return mode, "miss"
    return mode, None


def extract_published_prices(detail) -> dict:
    result = {}
    raw_items = []
    if not detail:
        return {"prices": {}, "raw_items": [], "restrictions": [], "rpm": None, "tpm": None}
    cfg = detail.get("priceConfig") or {}
    raw_items = list(cfg.get("priceItem") or [])
    for item in raw_items:
        label = str(item.get("label") or "")
        try:
            price = float(item.get("price"))
        except (TypeError, ValueError):
            continue
        unit = str(item.get("unit") or "")
        if "百万" in unit:
            per_million = price
        elif "千" in unit:
            per_million = price * 1000.0
        else:
            per_million = price
        if "缓存" in label or "cache" in label.lower():
            result["hit"] = per_million
        elif "输出" in label:
            result["out"] = per_million
        elif "输入" in label:
            result["miss"] = per_million
    restrictions = []
    for item in detail.get("restrictionConfig") or []:
        if isinstance(item, dict):
            restrictions.append({"label": item.get("label"), "value": item.get("value")})
    return {
        "prices": result,
        "raw_items": raw_items,
        "restrictions": restrictions,
        "rpm": detail.get("Rpm"),
        "tpm": detail.get("Tpm"),
    }


def build_price_table(model: str, bill_result, published_info: dict, logger: logging.Logger) -> dict:
    """Build active, clearly-sourced price table (CNY per 1M tokens)."""
    pub = dict(published_info.get("prices") or {})
    if not pub:
        if model == DEFAULT_MODEL:
            pub = dict(PUBLISHED_FALLBACK)
            pub_source = "fallback list constants"
        else:
            pub = {"miss": 0.0, "hit": 0.0, "out": 0.0}
            pub_source = "unavailable (zero placeholder)"
        logger.warning("published_price missing for %s; using %s", model, pub_source)
    else:
        pub_source = "GetModelDetail priceConfig"
    raw_latest = (bill_result or {}).get("latest") or {}
    table = {
        "model": model,
        "currency": "CNY per 1M tokens",
        "published": {t: {"per_million": pub.get(t, 0.0), "source": pub_source} for t in ("miss", "hit", "out")},
        "published_raw_items": published_info.get("raw_items") or [],
        "restrictions": published_info.get("restrictions") or [],
        "fetched_at": now_iso(),
        "bill_scan": {
            "row_count": (bill_result or {}).get("row_count"),
            "max_bill_start": (bill_result or {}).get("max_bill_start"),
            "months": (bill_result or {}).get("months"),
        },
    }
    for mode in ("normal", "offpeak"):
        table[mode] = {}
        for ttype in ("miss", "hit", "out"):
            entry = raw_latest.get(mode, {}).get(ttype)
            if entry:
                price = entry["per_million"]
                source = (
                    f"bill {mode} @ {entry['bill_start']} "
                    f"contract={entry['contract_price']} {entry['contract_unit']}"
                )
            elif model == DEFAULT_MODEL:
                price = CONTRACT_FALLBACK[mode][ttype]
                source = "fallback observed contract constants (bill scan missing this row)"
            elif mode == "normal":
                price = pub.get(ttype, 0.0)
                source = "published list fallback"
            else:
                price = table["normal"][ttype]["per_million"]
                source = "conservative fallback = normal price"
            table[mode][ttype] = {"per_million": price, "source": source}
    for mode in ("normal", "offpeak"):
        logger.info(
            "price[%s] miss=%.6f hit=%.6f out=%.6f CNY/1M | sources: miss=%s; hit=%s; out=%s",
            mode,
            table[mode]["miss"]["per_million"],
            table[mode]["hit"]["per_million"],
            table[mode]["out"]["per_million"],
            table[mode]["miss"]["source"],
            table[mode]["hit"]["source"],
            table[mode]["out"]["source"],
        )
    logger.info(
        "price[published] miss=%.6f hit=%.6f out=%.6f CNY/1M | source=%s",
        table["published"]["miss"]["per_million"],
        table["published"]["hit"]["per_million"],
        table["published"]["out"]["per_million"],
        pub_source,
    )
    return table


class OffpeakGate:
    """Off-peak configuration verification, window math and billing mode."""

    def __init__(self, args, logger: logging.Logger, key_config, service_info):
        self.args = args
        self.log = logger
        self.key_config = key_config or {}
        self.service_info = service_info or {}
        self.skip = bool(args.skip_offpeak_gate)
        self.tz = ZoneInfo(args.offpeak_tz)
        self.checks = []
        self.passed = False
        self.window = None  # (start time, end time)
        self.window_source = None
        self.idle_enabled = str(self.key_config.get("IdleSwitch")) == "1"
        self.model_offpeak = False
        self._window_lock = asyncio.Lock()
        self._paused = False
        self._last_wait_log = 0.0

    def model_in_offpeak(self, model: str) -> bool:
        models = self.key_config.get("OffpeakModels") or []
        return model in [str(x) for x in models]

    def evaluate(self, model: str) -> bool:
        checks = []
        if not FEE_AVAILABLE:
            checks.append(("ksyun_starflow_import", False, FEE_IMPORT_ERROR))
        else:
            checks.append(("ksyun_starflow_import", True, FEE_DIR))
        service = self.service_info
        if not service:
            checks.append(("GetApiService", False, "no response / API unavailable"))
        else:
            checks.append(
                (
                    "api_service_Status",
                    str(service.get("Status")) == "1",
                    f"Status={service.get('Status')}",
                )
            )
            checks.append(
                (
                    "account_OffPeakStatus",
                    str(service.get("OffPeakStatus")) == "1",
                    f"OffPeakStatus={service.get('OffPeakStatus')}",
                )
            )
        key = self.key_config
        if not key:
            checks.append(("api_key_found", False, "API key not found in DescribeApikeys"))
        else:
            checks.append(("api_key_found", True, f"KeyId={key.get('KeyId')} Name={key.get('Name')}"))
            checks.append(("api_key_Status", str(key.get("Status")) == "1", f"Status={key.get('Status')}"))
            names = key.get("AssociatedModelNames") or []
            all_assoc = bool(key.get("AllAssociatedModel"))
            model_assoc = all_assoc or model in names
            checks.append(
                (
                    "model_associated",
                    model_assoc,
                    f"model={model} all_associated={all_assoc} count={len(names)}",
                )
            )
            checks.append(
                (
                    "key_IdleSwitch",
                    self.idle_enabled,
                    f"IdleSwitch={key.get('IdleSwitch')} Start={key.get('IdleStartTime')} End={key.get('IdleEndTime')}",
                )
            )
            offpeak_models = [str(x) for x in (key.get("OffpeakModels") or [])]
            self.model_offpeak = model in offpeak_models
            checks.append(
                (
                    "model_in_OffpeakModels",
                    self.model_offpeak,
                    f"OffpeakModels={offpeak_models}",
                )
            )
            start_s = key.get("IdleStartTime")
            end_s = key.get("IdleEndTime")
            if self.args.offpeak_window_override:
                try:
                    s, e = self.args.offpeak_window_override.split("-")
                    self.window = (parse_hms(s), parse_hms(e))
                    self.window_source = f"CLI override {self.args.offpeak_window_override}"
                    checks.append(("window_configured", True, self.window_source))
                except Exception as e:
                    checks.append(("window_configured", False, f"invalid override: {e!r}"))
            elif self.idle_enabled and start_s and end_s:
                try:
                    self.window = (parse_hms(start_s), parse_hms(end_s))
                    self.window_source = f"API key IdleStartTime={start_s} IdleEndTime={end_s}"
                    checks.append(("window_configured", True, self.window_source))
                except Exception as e:
                    checks.append(("window_configured", False, f"invalid key times: {e!r}"))
            else:
                checks.append(
                    (
                        "window_configured",
                        False,
                        f"IdleStartTime={start_s} IdleEndTime={end_s} IdleSwitch={key.get('IdleSwitch')}",
                    )
                )
        self.checks = checks
        self.passed = all(ok for _, ok, _ in checks)
        for name, ok, detail in checks:
            self.log.info("gate_check %s=%s detail=%s", "PASS" if ok else "FAIL", name, detail)
        if not self.passed and not self.skip:
            self.log.error(
                "offpeak gate FAILED; refusing to send any model request. "
                "To fix, the API key's off-peak config must be enabled (IdleSwitch=1, "
                "IdleStartTime=00:00:00, IdleEndTime=08:00:00, OffpeakModels including %s) "
                "in console or via ModifyApikey with explicit user authorization. "
                "Enabling is irreversible per console warning.",
                model,
            )
        elif not self.passed and self.skip:
            self.log.warning(
                "TEST MODE: offpeak gate FAILED but --skip-offpeak-gate is set; "
                "requests will be billed at normal (busy) price"
            )
        return self.passed

    def in_window(self, when: dt.datetime | None = None) -> bool:
        if self.window is None:
            return False
        if when is None:
            when = dt.datetime.now(self.tz)
        elif when.tzinfo is None:
            when = when.replace(tzinfo=self.tz)
        local = when.astimezone(self.tz)
        secs = local.hour * 3600 + local.minute * 60 + local.second
        start = seconds_of_day(self.window[0])
        end = seconds_of_day(self.window[1])
        if start == end:
            return True
        if start < end:
            return start <= secs < end
        return secs >= start or secs < end

    def next_window_start(self, when: dt.datetime | None = None) -> dt.datetime:
        if self.window is None:
            raise FatalAPIError("offpeak window is not configured")
        if when is None:
            when = dt.datetime.now(self.tz)
        elif when.tzinfo is None:
            when = when.replace(tzinfo=self.tz)
        local = when.astimezone(self.tz)
        start_t = self.window[0]
        end_t = self.window[1]
        today_start = local.replace(
            hour=start_t.hour, minute=start_t.minute, second=start_t.second, microsecond=0
        )
        start = seconds_of_day(start_t)
        end = seconds_of_day(end_t)
        secs = local.hour * 3600 + local.minute * 60 + local.second
        if start == end or start < end:
            if secs < start:
                return today_start
            return today_start + dt.timedelta(days=1)
        # overnight window: outside only when end <= secs < start
        if end <= secs < start:
            return today_start
        # inside window: return now (next start is current window)
        return local

    def wait_info(self, when: dt.datetime | None = None) -> tuple[dt.datetime, float]:
        if when is None:
            when = dt.datetime.now(self.tz)
        nxt = self.next_window_start(when)
        return nxt, max(0.0, (nxt - when.astimezone(self.tz)).total_seconds())

    def billing_mode(self, when: dt.datetime | None = None) -> str:
        if self.idle_enabled and self.model_offpeak and self.in_window(when):
            return "offpeak"
        return "normal"

    def describe_window(self) -> dict:
        now = dt.datetime.now(self.tz)
        inside = self.in_window(now) if self.window else None
        nxt = None
        wait_s = None
        if self.window and not inside:
            nxt_dt, wait_s = self.wait_info(now)
            nxt = nxt_dt.isoformat(timespec="seconds")
        return {
            "timezone": self.args.offpeak_tz,
            "window_start": self.window[0].strftime("%H:%M:%S") if self.window else None,
            "window_end": self.window[1].strftime("%H:%M:%S") if self.window else None,
            "window_source": self.window_source,
            "now_local": now.isoformat(timespec="seconds"),
            "inside_window": inside,
            "next_window_start": nxt,
            "seconds_until_next": wait_s,
        }

class Burner:
    def __init__(self, args, logger, api: AccountAPI, price_table: dict, gate: OffpeakGate, key_id: str, model: str, api_key: str):
        self.args = args
        self.log = logger
        self.api = api
        self.price_table = price_table
        self.gate = gate
        self.key_id = key_id
        self.model = model
        self.api_key = api_key

        self.sem = asyncio.Semaphore(max(1, args.concurrency))
        self.rpm_window = deque()
        self.tpm_window = deque()
        self.lock = asyncio.Lock()
        self.log_lock = asyncio.Lock()
        self.window_lock = asyncio.Lock()

        self.total = 0
        self.hit = 0
        self.miss = 0
        self.out = 0
        self.reasoning = 0
        self.ok = 0
        self.fail = 0
        self.http_429 = 0
        self.mode_tokens = {
            "normal": {"hit": 0, "miss": 0, "out": 0, "requests": 0},
            "offpeak": {"hit": 0, "miss": 0, "out": 0, "requests": 0},
        }
        self.lat_sum = 0.0
        self.lat_n = 0
        self.stop = False
        self.stop_reason = None
        self.slots_left = 0
        self.throttle_until = 0.0
        self.cache_pause_until = 0.0
        self.last_req_hit_ratio = None
        self.batch_window_closed = False
        self.resumed_from_state = False
        self.last_ok = time.monotonic()
        self.t_start = time.monotonic()
        self.last_status_mono = 0.0
        self._paused_for_window = False
        self._last_wait_log = 0.0

        self.state_initialized = False
        self.state_started_at = now_iso()
        self.manifest_info = {}
        self.per_req_total = 0
        self.api_start_date = None
        self.api_baseline = None
        self.api_baseline_available = False
        self.finished = False
        self.finished_at = None

        self._log_fh = open(args.jsonl_log, "a", encoding="utf-8") if args.jsonl_log else None

    def close(self) -> None:
        if self._log_fh:
            self._log_fh.close()
            self._log_fh = None

    async def write_jsonl(self, record: dict) -> None:
        if not self._log_fh:
            return
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        async with self.log_lock:
            self._log_fh.write(line)
            self._log_fh.flush()

    # ---------------------------------------------------------- off-peak gate
    async def ensure_offpeak_window(self, phase: str, block: bool = True) -> None:
        """Block (or raise) unless currently inside the configured off-peak window.

        block=False is used by batch workers/preflight so they return control to
        the main loop at window close; the main loop then waits for the next
        window and runs a sequential cache warm-up before starting new traffic.
        """
        if self.gate.skip:
            return
        if self.gate.window is None:
            raise FatalAPIError(
                "offpeak gate is active but no valid window is configured; refusing to send"
            )
        if self.gate.in_window():
            return
        if not block or not self.args.wait_for_offpeak:
            raise OffpeakWindowClosed(
                f"outside off-peak window at {now_iso()} (phase={phase})"
            )
        async with self.window_lock:
            if self.gate.in_window():
                return
            if not self.args.wait_for_offpeak:
                raise OffpeakWindowClosed(
                    f"outside off-peak window at {now_iso()} (phase={phase})"
                )
            now = dt.datetime.now(self.gate.tz)
            nxt, wait_s = self.gate.wait_info(now)
            if not self._paused_for_window:
                self._paused_for_window = True
                self._last_wait_log = time.monotonic()
                self.log.info(
                    "offpeak_pause now_local=%s next_start=%s wait_s=%.0f phase=%s "
                    "action=no model requests sent outside off-peak window",
                    now.isoformat(timespec="seconds"),
                    nxt.isoformat(timespec="seconds"),
                    wait_s,
                    phase,
                )
            while not self.gate.in_window():
                now = dt.datetime.now(self.gate.tz)
                nxt, wait_s = self.gate.wait_info(now)
                remaining = wait_s
                if time.monotonic() - self._last_wait_log >= 300:
                    self.log.info(
                        "offpeak_wait now_local=%s next_start=%s remaining_s=%.0f",
                        now.isoformat(timespec="seconds"),
                        nxt.isoformat(timespec="seconds"),
                        remaining,
                    )
                    self._last_wait_log = time.monotonic()
                await asyncio.sleep(max(1.0, min(30.0, remaining)))
            self._paused_for_window = False
            now = dt.datetime.now(self.gate.tz)
            self.log.info(
                "offpeak_resume now_local=%s phase=%s billing_mode=%s",
                now.isoformat(timespec="seconds"),
                phase,
                self.gate.billing_mode(now),
            )

    def billing_mode_now(self, when: dt.datetime | None = None) -> str:
        if when is None:
            when = dt.datetime.now(self.gate.tz)
        return self.gate.billing_mode(when)

    # ------------------------------------------------------------------ state
    def _build_state_locked(self) -> dict:
        return {
            "version": 1,
            "job_signature": self.job_signature,
            "started_at": self.state_started_at,
            "updated_at": now_iso(),
            "finished": self.finished,
            "finished_at": self.finished_at,
            "stop_reason": self.stop_reason,
            "counters": {
                "total": self.total,
                "hit": self.hit,
                "miss": self.miss,
                "out": self.out,
                "reasoning": self.reasoning,
                "ok": self.ok,
                "fail": self.fail,
                "http_429": self.http_429,
                "lat_sum": self.lat_sum,
                "lat_n": self.lat_n,
            },
            "mode_tokens": {
                m: dict(self.mode_tokens[m]) for m in ("normal", "offpeak")
            },
            "per_req_total": self.per_req_total,
            "api_start_date": self.api_start_date,
            "api_baseline": self.api_baseline,
            "api_baseline_available": self.api_baseline_available,
            "manifest": self.manifest_info,
        }

    def save_state_locked(self) -> None:
        if not self.state_initialized:
            return
        atomic_write_json(self.args.state_file, self._build_state_locked())

    async def save_state(self) -> None:
        async with self.lock:
            self.save_state_locked()

    def _restore_from_state_locked(self, existing: dict) -> None:
        c = existing.get("counters") or {}
        self.total = int(c.get("total") or 0)
        self.hit = int(c.get("hit") or 0)
        self.miss = int(c.get("miss") or 0)
        self.out = int(c.get("out") or 0)
        self.reasoning = int(c.get("reasoning") or 0)
        self.ok = int(c.get("ok") or 0)
        self.fail = int(c.get("fail") or 0)
        self.http_429 = int(c.get("http_429") or 0)
        self.lat_sum = float(c.get("lat_sum") or 0.0)
        self.lat_n = int(c.get("lat_n") or 0)
        mt = existing.get("mode_tokens") or {}
        for mode in ("normal", "offpeak"):
            src = mt.get(mode) or {}
            self.mode_tokens[mode] = {
                "hit": int(src.get("hit") or 0),
                "miss": int(src.get("miss") or 0),
                "out": int(src.get("out") or 0),
                "requests": int(src.get("requests") or 0),
            }
        self.per_req_total = int(existing.get("per_req_total") or 0)
        self.state_started_at = existing.get("started_at") or self.state_started_at
        self.api_start_date = existing.get("api_start_date")
        self.api_baseline = existing.get("api_baseline")
        self.api_baseline_available = bool(existing.get("api_baseline_available"))

    def init_state(self, signature: dict, manifest: dict, calib_delta: dict, session_baseline) -> None:
        self.job_signature = signature
        self.manifest_info = dict(manifest)
        self.per_req_total = int(manifest.get("prompt_tokens") or 0) + 1
        existing = None if self.args.fresh else load_json_file(self.args.state_file)
        if existing and existing.get("job_signature") == signature:
            self._restore_from_state_locked(existing)
            self.resumed_from_state = True
            self.log.info(
                "state_resume file=%s total=%d ok=%d fail=%d started_at=%s per_req_total=%d",
                self.args.state_file,
                self.total,
                self.ok,
                self.fail,
                self.state_started_at,
                self.per_req_total,
            )
            if calib_delta.get("requests", 0) > 0:
                self.log.warning(
                    "calibration sent %d request(s) during resume; adding their tokens to restored state",
                    calib_delta["requests"],
                )
                self.total += int(calib_delta.get("total") or 0)
                self.hit += int(calib_delta.get("hit") or 0)
                self.miss += int(calib_delta.get("miss") or 0)
                self.out += int(calib_delta.get("out") or 0)
                self.reasoning += int(calib_delta.get("reasoning") or 0)
                self.ok += int(calib_delta.get("requests") or 0)
                for mode in ("normal", "offpeak"):
                    src = calib_delta.get("mode_tokens", {}).get(mode, {})
                    for k in ("hit", "miss", "out", "requests"):
                        self.mode_tokens[mode][k] += int(src.get(k) or 0)
            self.per_req_total = int(manifest.get("prompt_tokens") or 0) + 1
        else:
            if existing:
                stamp = dt.datetime.now().strftime("%y%m%dT%H%M%S")
                backup = f"{self.args.state_file}.bak.{stamp}"
                try:
                    os.replace(self.args.state_file, backup)
                    self.log.info(
                        "state_archive previous state mismatched new job signature -> %s",
                        backup,
                    )
                except Exception as e:  # noqa: BLE001
                    self.log.warning("state_archive failed: %r", e)
            self.state_started_at = now_iso()
            self.api_start_date = dt.datetime.now(BEIJING).date().isoformat()
            self.api_baseline = session_baseline
            self.api_baseline_available = session_baseline is not None
            self.log.info(
                "state_new file=%s total=%d (includes %d calibration request(s), %d tokens) "
                "api_baseline_available=%s api_baseline=%s",
                self.args.state_file,
                self.total,
                int(calib_delta.get("requests") or 0),
                self.total,
                self.api_baseline_available,
                json.dumps(self.api_baseline, ensure_ascii=False) if self.api_baseline else None,
            )
        self.state_initialized = True
        self.finished = False
        self.finished_at = None
        self.stop_reason = None
        self.save_state_locked()

    # ------------------------------------------------------------------ pacing
    async def pace(self, est_tokens: int, abort_on_window_close: bool = False):
        entry = None
        while True:
            wait_s = 0.05
            async with self.lock:
                now = time.monotonic()
                pause_until = max(self.throttle_until, self.cache_pause_until)
                if now < pause_until:
                    wait_s = min(0.5, max(0.05, pause_until - now))
                else:
                    if (
                        abort_on_window_close
                        and not self.gate.skip
                        and self.gate.window is not None
                        and not self.gate.in_window()
                    ):
                        raise OffpeakWindowClosed("off-peak window closed while pacing")
                    while self.rpm_window and now - self.rpm_window[0] > 60.0:
                        self.rpm_window.popleft()
                    while self.tpm_window and now - self.tpm_window[0][0] > 60.0:
                        self.tpm_window.popleft()
                    rpm_ok = (not self.args.rpm_cap) or (len(self.rpm_window) < self.args.rpm_cap)
                    used_tpm = sum(t for _, t in self.tpm_window)
                    tpm_ok = (not self.args.tpm_cap) or (used_tpm + est_tokens <= self.args.tpm_cap)
                    if rpm_ok and tpm_ok:
                        if self.args.rpm_cap:
                            self.rpm_window.append(now)
                        if self.args.tpm_cap:
                            entry = [now, est_tokens]
                            self.tpm_window.append(entry)
                        return entry
                    waits = [0.05]
                    if self.args.tpm_cap and self.tpm_window:
                        waits.append(max(0.05, min(0.5, 60.0 - (now - self.tpm_window[0][0]))))
                    if self.args.rpm_cap and self.rpm_window:
                        waits.append(max(0.05, min(0.5, 60.0 - (now - self.rpm_window[0]))))
                    if pause_until > now:
                        waits.append(max(0.05, min(0.5, pause_until - now)))
                    wait_s = min(waits[1:])
            await asyncio.sleep(wait_s)

    @staticmethod
    def build_payload_bytes(model: str, prompt: str) -> bytes:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
        }
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

    # ------------------------------------------------------------------- http
    async def send_once(
        self,
        session: aiohttp.ClientSession,
        payload_bytes: bytes,
        est_tokens: int,
        phase: str = "burn",
        block_on_window: bool = True,
    ) -> dict:
        timeout = aiohttp.ClientTimeout(total=self.args.timeout)
        headers = {"Content-Type": "application/json"}
        last_err = None
        for attempt in range(self.args.max_retries + 1):
            await self.ensure_offpeak_window(phase, block=block_on_window)
            pacing_entry = await self.pace(
                est_tokens, abort_on_window_close=not block_on_window
            )
            if (
                not self.gate.skip
                and self.gate.window is not None
                and not self.gate.in_window()
            ):
                if block_on_window and self.args.wait_for_offpeak:
                    await self.ensure_offpeak_window(phase, block=True)
                    async with self.lock:
                        if pacing_entry is not None:
                            pacing_entry[0] = time.monotonic()
                else:
                    raise OffpeakWindowClosed(
                        f"off-peak window closed after pacing (phase={phase})"
                    )
            mode_at_send = self.billing_mode_now()
            t0 = time.monotonic()
            text = ""
            status = 0
            reset_hdr = None
            try:
                async with self.sem:
                    async with session.post(
                        API_URL, data=payload_bytes, headers=headers, timeout=timeout
                    ) as resp:
                        status = resp.status
                        reset_hdr = resp.headers.get("x-tokenratelimit-reset")
                        text = await resp.text()
                latency = time.monotonic() - t0
                if status == 429:
                    server_reset = None
                    if reset_hdr is not None:
                        try:
                            server_reset = float(reset_hdr)
                        except (TypeError, ValueError):
                            server_reset = None
                    base_backoff = self.args.throttle_wait
                    if server_reset is not None:
                        base_backoff = max(base_backoff, min(300.0, server_reset + 2.0))
                    backoff = base_backoff + random.uniform(0, 3)
                    async with self.lock:
                        self.http_429 += 1
                        self.throttle_until = max(self.throttle_until, time.monotonic() + backoff)
                    last_err = f"HTTP 429: {text[:200]}"
                    self.log.warning(
                        "http_429 phase=%s attempt=%d backoff_s=%.1f reset_header=%s body=%s",
                        phase,
                        attempt + 1,
                        backoff,
                        reset_hdr,
                        text[:200],
                    )
                    continue
                if status >= 400:
                    low = text.lower()
                    if "context" in low or "length" in low or "too long" in low:
                        raise ContextTooLong(text[:300])
                    if status in (401, 403, 404) or (400 <= status < 500 and status not in (408, 409, 425)):
                        async with self.lock:
                            self.fail += 1
                            self.save_state_locked()
                        raise FatalAPIError(f"HTTP {status}: {text[:300]}")
                    last_err = f"HTTP {status}: {text[:200]}"
                    self.log.warning(
                        "http_retry phase=%s attempt=%d status=%d body=%s",
                        phase,
                        attempt + 1,
                        status,
                        text[:200],
                    )
                    await asyncio.sleep(min(2 ** attempt, 30) + random.uniform(0, 1))
                    continue
                data = json.loads(text)
                usage = data.get("usage") or {}
                actual = int(
                    usage.get("total_tokens")
                    or (
                        int(usage.get("prompt_tokens") or 0)
                        + int(usage.get("completion_tokens") or 0)
                    )
                )
                async with self.lock:
                    if pacing_entry is not None:
                        pacing_entry[1] = max(0, actual)
                return {
                    "usage": usage,
                    "latency_s": latency,
                    "billing_mode": mode_at_send,
                    "phase": phase,
                    "attempt": attempt + 1,
                }
            except ContextTooLong:
                raise
            except FatalAPIError:
                raise
            except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as e:
                last_err = repr(e)
                self.log.warning(
                    "request_retry phase=%s attempt=%d error=%s",
                    phase,
                    attempt + 1,
                    last_err,
                )
                await asyncio.sleep(min(2 ** attempt, 30) + random.uniform(0, 1))
        async with self.lock:
            self.fail += 1
            self.save_state_locked()
        raise RuntimeError(f"request failed after {self.args.max_retries + 1} tries: {last_err}")

    # --------------------------------------------------------------- accounting
    async def account(self, resp: dict, phase: str = "burn") -> tuple[bool, str | None]:
        usage = resp.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        c_details = usage.get("completion_tokens_details") or {}
        cached = int(
            details.get("cached_tokens")
            if details.get("cached_tokens") is not None
            else (usage.get("prompt_cache_hit_tokens") or 0)
        )
        miss = int(
            usage.get("prompt_cache_miss_tokens")
            if usage.get("prompt_cache_miss_tokens") is not None
            else max(0, pt - cached)
        )
        ct = int(usage.get("completion_tokens") or 0)
        rt = int(
            c_details.get("reasoning_tokens")
            if c_details.get("reasoning_tokens") is not None
            else (usage.get("reasoning_tokens") or 0)
        )
        mode = resp.get("billing_mode") or self.billing_mode_now()
        if mode not in ("normal", "offpeak"):
            mode = "normal"
        inp_tokens = cached + miss
        hit_ratio = (cached / inp_tokens) if inp_tokens else 1.0
        cache_guard_log = None
        async with self.lock:
            self.total += pt + ct
            self.hit += cached
            self.miss += miss
            self.out += ct
            self.reasoning += rt
            self.ok += 1
            self.last_ok = time.monotonic()
            self.last_req_hit_ratio = hit_ratio
            if (
                phase in ("burn", "preflight", "warm")
                and inp_tokens > 0
                and miss > 0
                and hit_ratio < float(self.args.warmup_min_hit_ratio)
            ):
                pause = float(self.args.cache_warm_wait)
                self.cache_pause_until = max(
                    self.cache_pause_until, time.monotonic() + pause
                )
                cache_guard_log = (
                    f"cache_miss_guard phase={phase} hit_pct={100.0 * hit_ratio:.2f} "
                    f"cached={cached} miss={miss} pause_s={pause:.1f} "
                    "action=delay_new_requests_for_cache_propagation"
                )
            self.mode_tokens[mode]["hit"] += cached
            self.mode_tokens[mode]["miss"] += miss
            self.mode_tokens[mode]["out"] += ct
            self.mode_tokens[mode]["requests"] += 1
            self.lat_sum += float(resp.get("latency_s") or 0.0)
            self.lat_n += 1
            if self.total >= self.args.target_tokens:
                self.stop = True
                if not self.stop_reason:
                    self.stop_reason = "target reached"
            self.save_state_locked()
            now_mono = time.monotonic()
            should_log = (
                now_mono - self.last_status_mono >= self.args.status_every_sec
                or self.total >= self.args.target_tokens
            )
            if should_log:
                self.last_status_mono = now_mono
            line = self._status_line_locked() if should_log else None
            record = {
                "ts": time.time(),
                "ts_local": now_iso(),
                "phase": phase,
                "model": self.model,
                "latency_s": round(float(resp.get("latency_s") or 0.0), 4),
                "attempt": resp.get("attempt", 1),
                "billing_mode": mode,
                "usage": usage,
                "cumulative": {
                    "total": self.total,
                    "hit": self.hit,
                    "miss": self.miss,
                    "out": self.out,
                    "ok": self.ok,
                    "fail": self.fail,
                    "http_429": self.http_429,
                    "cost_cny_est": self._cost_locked(),
                },
            }
        if cache_guard_log:
            self.log.warning("%s", cache_guard_log)
        await self.write_jsonl(record)
        return should_log, line

    def _cost_locked(self) -> float:
        total = 0.0
        for mode in ("normal", "offpeak"):
            p = self.price_table.get(mode) or {}
            tok = self.mode_tokens.get(mode) or {}
            if not p:
                continue
            total += (
                tok.get("miss", 0) * float(p["miss"]["per_million"])
                + tok.get("hit", 0) * float(p["hit"]["per_million"])
                + tok.get("out", 0) * float(p["out"]["per_million"])
            ) / 1e6
        return total

    def _cost_breakdown_locked(self) -> dict:
        result = {}
        for mode in ("normal", "offpeak"):
            p = self.price_table.get(mode) or {}
            tok = self.mode_tokens.get(mode) or {}
            c = (
                tok.get("miss", 0) * float(p["miss"]["per_million"])
                + tok.get("hit", 0) * float(p["hit"]["per_million"])
                + tok.get("out", 0) * float(p["out"]["per_million"])
            ) / 1e6 if p else 0.0
            result[mode] = {"tokens": dict(tok), "cost_cny_est": c}
        return result

    def _status_line_locked(self) -> str:
        el = max(time.monotonic() - self.t_start, 1e-9)
        rate = self.total / el * 60.0
        inp = self.hit + self.miss
        hit_pct = 100.0 * self.hit / inp if inp else 0.0
        remaining = max(0, self.args.target_tokens - self.total)
        done = 100.0 * self.total / self.args.target_tokens if self.args.target_tokens else 0.0
        eta = remaining / rate / 60.0 if rate > 0 else float("inf")
        return (
            f"[{el/60:6.2f} min] {self.total/1e9:8.4f}/"
            f"{self.args.target_tokens/1e9:.3f}B tok ({done:6.2f}%) "
            f"| hit {hit_pct:6.2f}% | {rate/1e6:7.2f}M tok/min "
            f"| ETA {eta:5.2f} min | cost_est {self._cost_locked():9.3f} CNY "
            f"| ok {self.ok} fail {self.fail} 429 {self.http_429} slots_left {self.slots_left}"
        )

    # -------------------------------------------------------------- calibration
    def _aligned_target(self) -> int:
        target = self.args.input_tokens
        block = self.args.align_block
        if block > 0 and target >= block:
            aligned = (target // block) * block
            if aligned != target:
                self.log.info("align input_tokens %d -> %d (block=%d)", target, aligned, block)
            return aligned
        return target

    async def calibrate(self, session: aiohttp.ClientSession, unit: str):
        """Return (payload_bytes, prompt_tokens, manifest)."""
        target = self._aligned_target()
        unit_hash = hashlib.sha256(unit.encode("utf-8")).hexdigest()[:16]
        manifest = load_json_file(MANIFEST_FILE)

        if (
            not self.args.force_recalibrate
            and manifest
            and manifest.get("model") == self.model
            and manifest.get("unit_hash") == unit_hash
            and manifest.get("target_tokens") == target
            and manifest.get("suffix") == SUFFIX
            and isinstance(manifest.get("n_units"), int)
            and manifest["n_units"] >= 1
        ):
            n_units = manifest["n_units"]
            prompt = unit * n_units + SUFFIX
            payload_bytes = self.build_payload_bytes(self.model, prompt)
            self.log.info(
                "calibrate manifest_locked_reused model=%s n_units=%d prompt_tokens=%s "
                "last_miss=%s bytes=%d file=%s",
                self.model,
                n_units,
                manifest.get("prompt_tokens"),
                manifest.get("miss_tokens"),
                len(payload_bytes),
                MANIFEST_FILE,
            )
            return payload_bytes, int(manifest.get("prompt_tokens") or target), manifest

        n_units = max(1, int(target * self.args.chars_per_token / len(unit)))
        self.log.info(
            "calibrate start model=%s aligned_target=%d unit_chars=%d units=%d chars_per_token=%.2f",
            self.model,
            target,
            len(unit),
            n_units,
            self.args.chars_per_token,
        )
        payload_bytes = b""
        last_pt = target
        last_usage = {}
        for i in range(6):
            prompt = unit * n_units + SUFFIX
            payload_bytes = self.build_payload_bytes(self.model, prompt)
            self.log.info(
                "calibrate probe=%d n_units=%d prompt_chars=%d payload_bytes=%d",
                i + 1,
                n_units,
                len(prompt),
                len(payload_bytes),
            )
            resp = await self.send_once(session, payload_bytes, target, phase="calibrate")
            last_usage = resp["usage"]
            should_log, line = await self.account(resp, phase="calibrate")
            if should_log and line:
                self.log.info("status %s", line)
            pt = int(last_usage.get("prompt_tokens") or 0)
            if not pt:
                raise RuntimeError("server returned no prompt_tokens; cannot calibrate")
            last_pt = pt
            miss = last_usage.get("prompt_cache_miss_tokens")
            self.log.info(
                "calibrate probe_result=%d n_units=%d prompt_tokens=%d miss=%s completion=%s",
                i + 1,
                n_units,
                pt,
                miss,
                last_usage.get("completion_tokens"),
            )
            if abs(pt - target) / max(target, 1) < 0.01:
                break
            new_n = max(1, round(n_units * target / pt))
            if new_n == n_units:
                self.log.warning(
                    "calibrate granularity limit: n_units stays %d prompt_tokens=%d target=%d "
                    "(unit granularity ~%d tokens); accepting closest feasible prompt",
                    n_units, pt, target, max(pt // max(n_units, 1), 1),
                )
                break
            n_units = new_n
        manifest = {
            "model": self.model,
            "unit_hash": unit_hash,
            "suffix": SUFFIX,
            "target_tokens": target,
            "n_units": n_units,
            "prompt_tokens": last_pt,
            "miss_tokens": last_usage.get("prompt_cache_miss_tokens"),
            "locked_at": now_iso(),
            "payload_bytes": len(payload_bytes),
        }
        save_manifest(manifest)
        self.log.info(
            "calibrate locked file=%s n_units=%d prompt_tokens=%d payload_bytes=%d",
            MANIFEST_FILE,
            n_units,
            last_pt,
            len(payload_bytes),
        )
        return payload_bytes, last_pt, manifest

    @staticmethod
    def _usage_cache_counts(usage: dict) -> tuple[int, int, int]:
        pt = int(usage.get("prompt_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached = int(
            details.get("cached_tokens")
            if details.get("cached_tokens") is not None
            else (usage.get("prompt_cache_hit_tokens") or 0)
        )
        miss = int(
            usage.get("prompt_cache_miss_tokens")
            if usage.get("prompt_cache_miss_tokens") is not None
            else max(0, pt - cached)
        )
        return pt, cached, miss

    async def cache_warmup(
        self,
        session: aiohttp.ClientSession,
        payload_bytes: bytes,
        est_per_req: int,
        reason: str = "startup",
    ) -> None:
        """Sequential warm probes until the cached prefix is confirmed hit-heavy.

        A cold 978k prompt takes ~105s and parallel requests immediately after it
        can miss on other backend nodes.  Sending probes one at a time, waiting
        for propagation after a miss-heavy response, and requiring consecutive
        high-hit confirmations gives near-100% cache hits before concurrency.
        Warm-up requests count toward the target token budget.
        """
        if not self.args.warmup:
            return
        min_ratio = float(self.args.warmup_min_hit_ratio)
        need_consec = max(1, int(self.args.warmup_high_hit_reqs))
        max_probes = max(need_consec, int(self.args.warmup_max_probes))
        wait_base = max(0.0, float(self.args.cache_warm_wait))

        async with self.lock:
            if self.stop or self.total >= self.args.target_tokens:
                return
        self.log.info(
            "cache_warmup_begin reason=%s ok=%d total=%d last_hit_ratio=%s "
            "min_ratio=%.4f need_consec=%d max_probes=%d warm_wait_s=%.1f",
            reason,
            self.ok,
            self.total,
            f"{self.last_req_hit_ratio:.4f}" if self.last_req_hit_ratio is not None else "n/a",
            min_ratio,
            need_consec,
            max_probes,
            wait_base,
        )
        if (
            self.ok > 0
            and self.last_req_hit_ratio is not None
            and self.last_req_hit_ratio < min_ratio
            and wait_base > 0
            and time.monotonic() >= self.cache_pause_until
        ):
            self.log.info(
                "cache_warmup_wait reason=propagation_after_miss phase=before_first_probe "
                "last_hit_pct=%.3f wait_s=%.1f",
                100.0 * self.last_req_hit_ratio,
                wait_base,
            )
            await asyncio.sleep(wait_base)

        streak = 0
        probes = 0
        fail_streak = 0
        while probes < max_probes and streak < need_consec:
            async with self.lock:
                if self.stop or self.total >= self.args.target_tokens:
                    break
                remaining = self.args.target_tokens - self.total
            if remaining <= est_per_req:
                self.log.info(
                    "cache_warmup_skip_remaining remaining=%d est_per_req=%d",
                    remaining,
                    est_per_req,
                )
                break
            probes += 1
            try:
                resp = await self.send_once(
                    session, payload_bytes, est_per_req, phase="warmup", block_on_window=True
                )
            except OffpeakWindowClosed:
                raise
            except (FatalAPIError, ContextTooLong):
                raise
            except Exception as e:  # noqa: BLE001
                self.log.warning(
                    "cache_warmup_probe_error probe=%d/%d error=%r wait_s=%.1f",
                    probes,
                    max_probes,
                    e,
                    wait_base,
                )
                streak = 0
                fail_streak += 1
                if fail_streak <= 2 and wait_base > 0:
                    await asyncio.sleep(min(180.0, wait_base * fail_streak))
                continue
            should_log, line = await self.account(resp, phase="warmup")
            if should_log and line:
                self.log.info("status %s", line)
            pt, cached, miss = self._usage_cache_counts(resp.get("usage") or {})
            inp = cached + miss
            ratio = (cached / inp) if inp else 1.0
            if ratio >= min_ratio:
                streak += 1
                fail_streak = 0
            else:
                streak = 0
                fail_streak += 1
            self.log.info(
                "cache_warmup_probe probe=%d/%d reason=%s hit_pct=%.3f cached=%d miss=%d "
                "prompt=%d latency_s=%.2f streak=%d/%d",
                probes,
                max_probes,
                reason,
                100.0 * ratio,
                cached,
                miss,
                pt,
                float(resp.get("latency_s") or 0.0),
                streak,
                need_consec,
            )
            if streak >= need_consec:
                break
            if ratio < min_ratio and wait_base > 0 and fail_streak > 0:
                wait_next = min(180.0, wait_base * fail_streak)
                self.log.warning(
                    "cache_warmup_low_hit probe=%d/%d hit_pct=%.3f miss=%d "
                    "action=wait_%.1fs_before_next_probe",
                    probes,
                    max_probes,
                    100.0 * ratio,
                    miss,
                    wait_next,
                )
                await asyncio.sleep(wait_next)
        if streak >= need_consec:
            self.log.info(
                "cache_warmup_ready reason=%s probes=%d streak=%d/%d last_hit_pct=%.3f",
                reason,
                probes,
                streak,
                need_consec,
                100.0 * (self.last_req_hit_ratio or 0.0),
            )
        else:
            self.log.warning(
                "cache_warmup_incomplete reason=%s probes=%d streak=%d/%d "
                "last_hit_ratio=%s; continuing with cache-miss pacing guard",
                reason,
                probes,
                streak,
                need_consec,
                f"{self.last_req_hit_ratio:.4f}" if self.last_req_hit_ratio is not None else "n/a",
            )

    async def preflight_parallel(
        self, session: aiohttp.ClientSession, payload_bytes: bytes, est_per_req: int
    ) -> None:
        n = int(self.args.preflight_reqs)
        if n <= 0:
            return
        async with self.lock:
            remaining = max(0, self.args.target_tokens - self.total)
        max_by_target = remaining // max(est_per_req, 1)
        if n > max_by_target:
            self.log.info(
                "preflight capped by target remaining=%d est_per_req=%d requested=%d allowed=%d",
                remaining,
                est_per_req,
                n,
                max_by_target,
            )
            n = int(max_by_target)
        if n <= 0:
            return
        self.log.info(
            "preflight start parallel=%d concurrency=%d est_tokens_per_req=%d",
            n,
            self.args.concurrency,
            est_per_req,
        )
        coros = [
            self.send_once(
                session, payload_bytes, est_per_req, phase="preflight", block_on_window=False
            )
            for _ in range(n)
        ]
        results = await asyncio.gather(*coros, return_exceptions=True)
        hits = 0
        misses = 0
        errs = 0
        oks = 0
        window_closed = False
        fatal = None
        for r in results:
            if isinstance(r, Exception):
                errs += 1
                if isinstance(r, OffpeakWindowClosed):
                    if self.args.wait_for_offpeak and not self.gate.skip:
                        window_closed = True
                    else:
                        fatal = r
                elif isinstance(r, (FatalAPIError, ContextTooLong)):
                    fatal = r
                self.log.warning("preflight error: %r", r)
                continue
            oks += 1
            should_log, line = await self.account(r, phase="preflight")
            if should_log and line:
                self.log.info("status %s", line)
            _, c, m = self._usage_cache_counts(r.get("usage") or {})
            hits += c
            misses += m
        denom = max(hits + misses, 1)
        hit_pct = 100.0 * hits / denom
        self.log.info(
            "preflight result ok=%d error=%d hit_pct=%.2f cached_tokens=%d miss_tokens=%d "
            "window_closed=%s",
            oks,
            errs,
            hit_pct,
            hits,
            misses,
            window_closed,
        )
        if fatal is not None:
            async with self.lock:
                self.stop = True
                self.stop_reason = f"preflight fatal: {fatal}"
            if isinstance(fatal, OffpeakWindowClosed):
                self.log.warning("preflight aborted: %s", fatal)
            else:
                self.log.error("preflight aborted: %r", fatal)
        return {
            "requested": n,
            "ok": oks,
            "errors": errs,
            "hits": hits,
            "misses": misses,
            "hit_pct": hit_pct,
            "window_closed": window_closed,
        }

    async def compute_slots(self) -> None:
        async with self.lock:
            remaining = max(0, self.args.target_tokens - self.total)
            est = max(self.per_req_total, 1)
            if remaining <= 0:
                self.slots_left = 0
                if not self.stop_reason:
                    self.stop_reason = "target reached"
                self.log.info("slots planned=0 already reached target total=%d", self.total)
                return
            planned = (remaining + est - 1) // est
            self.slots_left = planned
            self.log.info(
                "slots planned=%d remaining_tokens=%d per_req_est=%d predicted_final_total=%d "
                "target=%d overshoot_max=%d",
                planned,
                remaining,
                est,
                self.total + planned * est,
                self.args.target_tokens,
                planned * est - remaining,
            )

    # ------------------------------------------------------------------ workers
    async def worker(
        self, session: aiohttp.ClientSession, payload_bytes: bytes, est_per_req: int, worker_id: int
    ):
        """Process at most one request per batch so the main loop can pause and
        re-warm the cache at off-peak window boundaries and long idle gaps."""
        async with self.lock:
            if self.stop or self.slots_left <= 0:
                return
            self.slots_left -= 1
        try:
            resp = await self.send_once(
                session,
                payload_bytes,
                est_per_req,
                phase="burn",
                block_on_window=False,
            )
        except OffpeakWindowClosed as e:
            async with self.lock:
                self.slots_left += 1
                if self.gate.skip or not self.args.wait_for_offpeak:
                    self.stop = True
                    self.stop_reason = "offpeak window closed"
                    self.save_state_locked()
                else:
                    self.batch_window_closed = True
            if self.stop:
                self.log.info("worker %d stopped: %s", worker_id, e)
            else:
                self.log.info("worker %d paused at window close: %s", worker_id, e)
            return
        except ContextTooLong as e:
            async with self.lock:
                self.fail += 1
                self.stop = True
                self.stop_reason = "context too long"
                self.save_state_locked()
            self.log.error(
                "abort context too long: %s — lower --input-tokens and resume", e
            )
            return
        except FatalAPIError as e:
            async with self.lock:
                self.stop = True
                self.stop_reason = f"fatal API error: {e}"
            self.log.error("abort fatal API error: %s", e)
            return
        except RuntimeError as e:
            async with self.lock:
                self.fail += 1
                self.stop = True
                self.stop_reason = f"request failed: {e}"
                self.save_state_locked()
            self.log.error("abort request failure: %s", e)
            return
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            async with self.lock:
                self.fail += 1
                self.stop = True
                self.stop_reason = f"unexpected worker error: {e!r}"
                self.save_state_locked()
            self.log.error("abort unexpected worker error: %r", e)
            return
        should_log, line = await self.account(resp, phase="burn")
        if should_log and line:
            self.log.info("status %s", line)

    async def warmer(
        self, session: aiohttp.ClientSession, payload_bytes: bytes, est_per_req: int
    ):
        """If traffic stalls (e.g. long backoff), keep the cached prefix warm."""
        interval = float(self.args.warm_every or 0)
        if interval <= 0:
            return
        while True:
            await asyncio.sleep(10)
            async with self.lock:
                if self.stop or self.slots_left <= 0:
                    return
                stale = (time.monotonic() - self.last_ok) >= interval
            if not stale:
                continue
            async with self.lock:
                if self.stop or self.slots_left <= 0:
                    return
                self.slots_left -= 1
            try:
                resp = await self.send_once(
                    session,
                    payload_bytes,
                    est_per_req,
                    phase="warm",
                    block_on_window=False,
                )
            except OffpeakWindowClosed as e:
                async with self.lock:
                    self.slots_left += 1
                    if self.gate.skip or not self.args.wait_for_offpeak:
                        self.stop = True
                        self.stop_reason = "offpeak window closed"
                        self.save_state_locked()
                    else:
                        self.batch_window_closed = True
                if self.stop:
                    self.log.info("warmer stopped: %s", e)
                else:
                    self.log.info("warmer paused at window close: %s", e)
                return
            except (FatalAPIError, ContextTooLong) as e:
                async with self.lock:
                    self.slots_left += 1
                    self.stop = True
                    self.stop_reason = f"warmer fatal: {e}"
                self.log.error("warmer fatal error: %r", e)
                return
            except Exception as e:  # noqa: BLE001
                async with self.lock:
                    self.slots_left += 1
                    self.save_state_locked()
                self.log.warning("warmer refresh failed (will retry later): %r", e)
                continue
            should_log, line = await self.account(resp, phase="warm")
            if should_log and line:
                self.log.info("status %s", line)
            self.log.info("warmer cache refreshed")

    # ------------------------------------------------------------- API checks
    def snapshot_counters(self) -> dict:
        return {
            "total": self.total,
            "hit": self.hit,
            "miss": self.miss,
            "out": self.out,
            "reasoning": self.reasoning,
            "ok": self.ok,
            "fail": self.fail,
            "http_429": self.http_429,
            "lat_sum": self.lat_sum,
            "lat_n": self.lat_n,
            "mode_tokens": {
                m: dict(self.mode_tokens[m]) for m in ("normal", "offpeak")
            },
        }

    @staticmethod
    def diff_counters(before: dict, after: dict) -> dict:
        delta = {}
        for k in ("total", "hit", "miss", "out", "reasoning", "ok", "fail", "http_429"):
            delta[k] = int(after.get(k, 0) - before.get(k, 0))
        delta["lat_sum"] = float(after.get("lat_sum", 0) - before.get("lat_sum", 0))
        delta["lat_n"] = int(after.get("lat_n", 0) - before.get("lat_n", 0))
        delta["requests"] = int(after.get("ok", 0) - before.get("ok", 0))
        delta["mode_tokens"] = {}
        for m in ("normal", "offpeak"):
            bm = before.get("mode_tokens", {}).get(m, {})
            am = after.get("mode_tokens", {}).get(m, {})
            delta["mode_tokens"][m] = {
                k: int(am.get(k, 0) - bm.get(k, 0)) for k in ("hit", "miss", "out", "requests")
            }
        return delta

    def api_job_totals_sync(self, start_date_str, baseline, baseline_available):
        if not self.api.available or not self.key_id or not start_date_str:
            return None
        try:
            start_date = dt.date.fromisoformat(start_date_str)
        except Exception:
            start_date = dt.datetime.now(BEIJING).date()
        today = dt.datetime.now(BEIJING).date()
        if start_date > today:
            start_date = today
        totals = {
            "total": 0,
            "input": 0,
            "output": 0,
            "hit": 0,
            "miss": 0,
            "input_image": 0,
            "ok_days": 0,
            "failed_days": 0,
            "days": {},
        }
        base = baseline if isinstance(baseline, dict) else {}
        d = start_date
        guard = 0
        while d <= today and guard < 60:
            day_info = self.api.query_token_day_total(d, self.key_id, self.model)
            if day_info is None:
                totals["failed_days"] += 1
                day_info = {
                    "day": d.isoformat(),
                    "InputToken": 0,
                    "OutputToken": 0,
                    "TotalToken": 0,
                    "TotalCacheToken": 0,
                    "TotalCacheMissToken": 0,
                    "row_found": False,
                    "api_error": True,
                }
            else:
                totals["ok_days"] += 1
            vals = {
                "input": int(day_info.get("InputToken") or 0),
                "output": int(day_info.get("OutputToken") or 0),
                "total": int(day_info.get("TotalToken") or 0),
                "hit": int(day_info.get("TotalCacheToken") or 0),
                "miss": int(day_info.get("TotalCacheMissToken") or 0),
            }
            if baseline_available and d == start_date and base:
                for k in ("input", "output", "total", "hit", "miss"):
                    vals[k] = max(0, vals[k] - int(base.get(
                        {"input": "InputToken", "output": "OutputToken", "total": "TotalToken",
                         "hit": "TotalCacheToken", "miss": "TotalCacheMissToken"}[k]
                    ) or 0))
            for k in ("input", "output", "total", "hit", "miss"):
                totals[k] += vals[k]
            totals["days"][d.isoformat()] = {
                **vals,
                "raw_total": int(day_info.get("TotalToken") or 0),
                "api_error": bool(day_info.get("api_error")),
                "row_found": bool(day_info.get("row_found")),
            }
            d = d + dt.timedelta(days=1)
            guard += 1
        totals["start_date"] = start_date.isoformat()
        totals["end_date"] = today.isoformat()
        totals["baseline_available"] = bool(baseline_available)
        return totals

    async def api_check(self, phase: str):
        if not self.api.available or not self.key_id:
            return None
        async with self.lock:
            start_date_str = self.api_start_date
            baseline = self.api_baseline
            baseline_available = self.api_baseline_available
            local_total = self.total
        if not start_date_str:
            start_date_str = dt.datetime.now(BEIJING).date().isoformat()
        info = await asyncio.to_thread(
            self.api_job_totals_sync, start_date_str, baseline, baseline_available
        )
        if info is None:
            self.log.warning("api_check phase=%s unavailable", phase)
            return None
        delta = info["total"] - local_total
        note = "accurate (baseline subtracted)" if baseline_available else "baseline unavailable: total includes pre-job usage"
        self.log.info(
            "api_check phase=%s days=%s..%s local_total=%d api_job_total=%d delta_api_minus_local=%d "
            "api_hit=%d api_miss=%d api_out=%d ok_days=%d failed_days=%d note=%s",
            phase,
            info.get("start_date"),
            info.get("end_date"),
            local_total,
            info["total"],
            delta,
            info["hit"],
            info["miss"],
            info["output"],
            info["ok_days"],
            info["failed_days"],
            note,
        )
        if (
            baseline_available
            and info["total"] >= self.args.target_tokens
            and local_total < self.args.target_tokens
        ):
            async with self.lock:
                if not self.stop:
                    self.stop = True
                    self.stop_reason = "API token statistics reached target"
                self.save_state_locked()
            self.log.warning(
                "api_check triggered stop: api_job_total=%d >= target=%d while local_total=%d",
                info["total"],
                self.args.target_tokens,
                local_total,
            )
        return info

    async def api_monitor(self):
        interval = float(self.args.api_check_every or 0)
        if interval <= 0 or not self.api.available:
            return
        while True:
            try:
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                return
            if self.stop:
                return
            try:
                await self.api_check("running")
            except asyncio.CancelledError:
                return
            except Exception as e:  # noqa: BLE001
                self.log.warning("api_monitor error: %r", e)

    # ------------------------------------------------------------- final report
    def build_summary(self, api_final=None, bill_summary=None, final=True) -> dict:
        el = max(time.monotonic() - self.t_start, 1e-9)
        inp = self.hit + self.miss
        hit_pct = 100.0 * self.hit / inp if inp else 0.0
        breakdown = self._cost_breakdown_locked()
        stop_reason = self.stop_reason or (
            "target reached" if self.total >= self.args.target_tokens else "incomplete"
        )
        return {
            "generated_at": now_iso(),
            "final": final,
            "stop_reason": stop_reason,
            "model": self.model,
            "key_id": self.key_id,
            "target_tokens": self.args.target_tokens,
            "target_reached": self.total >= self.args.target_tokens,
            "elapsed_s": round(el, 3),
            "wall_elapsed_s": round(time.monotonic() - self.wall_t0, 3) if hasattr(self, "wall_t0") else None,
            "started_at": self.state_started_at,
            "counters": {
                "total": self.total,
                "hit": self.hit,
                "miss": self.miss,
                "out": self.out,
                "reasoning": self.reasoning,
                "requests_ok": self.ok,
                "requests_fail": self.fail,
                "http_429": self.http_429,
            },
            "cache_hit_ratio_pct": round(hit_pct, 4),
            "throughput_tokens_per_min": self.total / el * 60.0 if el else 0.0,
            "avg_latency_s": self.lat_sum / self.lat_n if self.lat_n else 0.0,
            "cost_cny_est_total": self._cost_locked(),
            "mode_breakdown": breakdown,
            "prices": self.price_table,
            "offpeak_gate": {
                "skipped_for_test": self.gate.skip,
                "passed": self.gate.passed,
                "checks": [
                    {"name": n, "passed": bool(ok), "detail": d}
                    for n, ok, d in self.gate.checks
                ],
                "window": self.gate.describe_window(),
                "key_config": self.gate.key_config,
                "api_service": self.gate.service_info,
            },
            "manifest": self.manifest_info,
            "api_baseline": self.api_baseline,
            "api_baseline_available": self.api_baseline_available,
            "api_final": api_final,
            "bill_summary": bill_summary,
            "args_safe": {
                "env_file": self.args.env_file,
                "accesskey_file": self.args.accesskey_file,
                "input_tokens_requested": self.args.input_tokens,
                "align_block": self.args.align_block,
                "preflight_reqs": self.args.preflight_reqs,
                "concurrency": self.args.concurrency,
                "tpm_cap": self.args.tpm_cap,
                "rpm_cap": self.args.rpm_cap,
                "tpm_cap_requested": getattr(self.args, "tpm_cap_requested", None),
                "rpm_cap_requested": getattr(self.args, "rpm_cap_requested", None),
                "model_tpm": getattr(self.args, "model_tpm", None),
                "model_rpm": getattr(self.args, "model_rpm", None),
                "rate_safety_factor": self.args.rate_safety_factor,
                "ignore_model_rate_caps": self.args.ignore_model_rate_caps,
                "warmup": self.args.warmup,
                "cache_warm_wait": self.args.cache_warm_wait,
                "warmup_high_hit_reqs": self.args.warmup_high_hit_reqs,
                "warmup_min_hit_ratio": self.args.warmup_min_hit_ratio,
                "warmup_max_probes": self.args.warmup_max_probes,
                "cache_idle_warm_sec": self.args.cache_idle_warm_sec,
                "api_final_wait": self.args.api_final_wait,
                "api_final_poll": self.args.api_final_poll,
                "warm_every": self.args.warm_every,
                "chars_per_token": self.args.chars_per_token,
                "timeout": self.args.timeout,
                "max_retries": self.args.max_retries,
                "throttle_wait": self.args.throttle_wait,
                "offpeak_tz": self.args.offpeak_tz,
                "offpeak_window_override": self.args.offpeak_window_override,
                "wait_for_offpeak": self.args.wait_for_offpeak,
                "skip_offpeak_gate": self.args.skip_offpeak_gate,
                "max_test_tokens": self.args.max_test_tokens,
            },
            "files": {
                "log_file": self.args.log_file,
                "jsonl_log": self.args.jsonl_log,
                "state_file": self.args.state_file,
                "summary_file": self.args.summary_file,
                "manifest_file": MANIFEST_FILE,
                "filler_file": FILLER_FILE,
            },
        }

    def log_summary(self, summary: dict) -> None:
        b = summary["counters"]
        self.log.info("===== summary final=%s =====", summary["final"])
        self.log.info("stop_reason=%s target_reached=%s", summary["stop_reason"], summary["target_reached"])
        self.log.info(
            "tokens total=%d hit=%d miss=%d out=%d reasoning=%d | target=%d",
            b["total"], b["hit"], b["miss"], b["out"], b["reasoning"], summary["target_tokens"],
        )
        self.log.info(
            "cache_hit_ratio=%.4f%% throughput=%.2fM tok/min avg_latency=%.3fs elapsed=%.1fs",
            summary["cache_hit_ratio_pct"],
            summary["throughput_tokens_per_min"] / 1e6,
            summary["avg_latency_s"],
            summary["elapsed_s"],
        )
        self.log.info(
            "requests ok=%d fail=%d http_429=%d | cost_est=%.4f CNY",
            b["requests_ok"], b["requests_fail"], b["http_429"], summary["cost_cny_est_total"],
        )
        for mode in ("normal", "offpeak"):
            mb = summary["mode_breakdown"][mode]
            t = mb["tokens"]
            self.log.info(
                "cost_mode=%s requests=%d hit=%d miss=%d out=%d cost_est=%.4f CNY",
                mode, t.get("requests", 0), t.get("hit", 0), t.get("miss", 0),
                t.get("out", 0), mb["cost_cny_est"],
            )
        api_final = summary.get("api_final")
        if api_final:
            self.log.info(
                "api_final total=%d hit=%d miss=%d out=%d delta_vs_local=%d baseline_available=%s",
                api_final.get("total", 0),
                api_final.get("hit", 0),
                api_final.get("miss", 0),
                api_final.get("output", 0),
                api_final.get("total", 0) - b["total"],
                api_final.get("baseline_available"),
            )
        else:
            self.log.info("api_final unavailable")
        bill = summary.get("bill_summary")
        if bill:
            if bill.get("error"):
                self.log.info("bill_summary error=%s", bill["error"])
            else:
                self.log.info(
                    "bill_summary month=%s since=%s visible_rows=%d visible_k_token=%.3f visible_cny=%.4f "
                    "(note: Ksyun bills lag usage; 0 rows right after a run is normal)",
                    bill.get("month"), bill.get("since"), bill.get("row_count", 0),
                    bill.get("total_quantity_k_token", 0.0), bill.get("total_amount_cny", 0.0),
                )
                for g in bill.get("groups", [])[:12]:
                    self.log.info(
                        "bill_row start=%s mode=%s qty_k_token=%.3f cny=%.4f contract=%s factor=%s",
                        g.get("bill_start"), g.get("mode"), g.get("quantity_k_token", 0.0),
                        g.get("amount_cny", 0.0), g.get("contract_price"), g.get("price_factor"),
                    )
        self.log.info("log_file=%s jsonl_log=%s state_file=%s summary_file=%s",
                      self.args.log_file, self.args.jsonl_log, self.args.state_file, self.args.summary_file)

    async def final_report(self, final: bool = True) -> dict:
        api_final = None
        bill_summary = None
        async with self.lock:
            local_total = self.total
            est = max(1, int(self.per_req_total or 1))
        tolerance = max(1000, int(est * 0.01))
        wait_deadline = time.monotonic() + max(0.0, float(self.args.api_final_wait))
        poll = max(1.0, float(self.args.api_final_poll))
        attempt = 0
        while True:
            attempt += 1
            try:
                api_final = await self.api_check(
                    "final" if attempt == 1 else f"final_wait_{attempt}"
                )
            except Exception as e:  # noqa: BLE001
                self.log.warning("final api_check failed attempt=%d error=%r", attempt, e)
                api_final = None
            if (
                api_final is None
                or not self.api_baseline_available
                or local_total <= 0
                or float(self.args.api_final_wait) <= 0
            ):
                break
            api_total = int(api_final.get("total") or 0)
            delta = api_total - local_total
            if api_total >= local_total - tolerance:
                self.log.info(
                    "api_final_caught_up attempt=%d local_total=%d api_job_total=%d delta=%d "
                    "tolerance=%d",
                    attempt,
                    local_total,
                    api_total,
                    delta,
                    tolerance,
                )
                break
            remaining_wait = wait_deadline - time.monotonic()
            if remaining_wait <= 0:
                self.log.warning(
                    "api_final_still_lagging attempt=%d local_total=%d api_job_total=%d "
                    "delta=%d tolerance=%d waited_s=%.0f (QueryTokenData updates asynchronously; "
                    "local accounting is exact)",
                    attempt,
                    local_total,
                    api_total,
                    delta,
                    tolerance,
                    float(self.args.api_final_wait),
                )
                break
            sleep_s = min(poll, remaining_wait)
            self.log.info(
                "api_final_wait attempt=%d local_total=%d api_job_total=%d delta=%d "
                "tolerance=%d sleep_s=%.1f",
                attempt,
                local_total,
                api_total,
                delta,
                tolerance,
                sleep_s,
            )
            await asyncio.sleep(sleep_s)
        if self.api.available and self.key_id and self.api_start_date:
            try:
                started = dt.datetime.fromisoformat(self.state_started_at)
                since = started.astimezone(BEIJING).strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                since = f"{self.api_start_date} 00:00:00"
            try:
                bill_summary = await asyncio.to_thread(
                    self.api.recent_bill_summary, self.model, since
                )
            except Exception as e:  # noqa: BLE001
                bill_summary = {"error": repr(e)}
        summary = self.build_summary(api_final=api_final, bill_summary=bill_summary, final=final)
        self.log_summary(summary)
        try:
            atomic_write_json(self.args.summary_file, summary)
        except Exception as e:  # noqa: BLE001
            self.log.warning("summary file write failed: %r", e)
        async with self.lock:
            if final and self.total >= self.args.target_tokens:
                self.finished = True
                self.finished_at = now_iso()
                if not self.stop_reason:
                    self.stop_reason = "target reached"
            self.save_state_locked()
        return summary

    # --------------------------------------------------------------------- run
    async def run(self) -> int:
        self.wall_t0 = time.monotonic()
        self.log.info(
            "run_begin wall_started_at=%s model=%s key_id=%s target=%d gate_skipped=%s",
            now_iso(),
            self.model,
            self.key_id,
            self.args.target_tokens,
            self.gate.skip,
        )
        await self.ensure_offpeak_window("startup")
        self.t_start = time.monotonic()
        self.last_ok = self.t_start
        self.last_status_mono = 0.0

        session_baseline = None
        if self.api.available and self.key_id:
            today = dt.datetime.now(BEIJING).date()
            try:
                session_baseline = await asyncio.to_thread(
                    self.api.query_token_day_total, today, self.key_id, self.model
                )
            except Exception as e:  # noqa: BLE001
                self.log.warning("api baseline query failed: %r", e)
                session_baseline = None
            if session_baseline is not None:
                self.log.info(
                    "api_baseline_before_run day=%s input=%d output=%d total=%d hit=%d miss=%d",
                    today.isoformat(),
                    session_baseline.get("InputToken", 0),
                    session_baseline.get("OutputToken", 0),
                    session_baseline.get("TotalToken", 0),
                    session_baseline.get("TotalCacheToken", 0),
                    session_baseline.get("TotalCacheMissToken", 0),
                )
            else:
                self.log.warning("api_baseline_before_run unavailable; API reconciliation will be approximate")

        unit = load_or_create_filler(self.log)
        pool_limit = max(self.args.concurrency * 2, 64)
        connector = aiohttp.TCPConnector(limit=pool_limit, ttl_dns_cache=600)
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
            before = self.snapshot_counters()
            try:
                payload_bytes, est_prompt, manifest = await self.calibrate(session, unit)
            except ContextTooLong as e:
                self.log.error(
                    "calibrate context too long: %s — lower --input-tokens and retry", e
                )
                return 4
            except OffpeakWindowClosed as e:
                self.log.error("calibrate aborted: %s", e)
                return 3
            except FatalAPIError as e:
                self.log.error("calibrate fatal API error: %s", e)
                return 4
            except Exception as e:  # noqa: BLE001
                self.log.error("calibrate failed: %r", e)
                return 4
            after = self.snapshot_counters()
            calib_delta = self.diff_counters(before, after)
            self.log.info("calibrate_delta %s", json.dumps(calib_delta, ensure_ascii=False))

            signature = {
                "model": self.model,
                "target_tokens": self.args.target_tokens,
                "input_target": int(manifest.get("target_tokens") or 0),
                "unit_hash": manifest.get("unit_hash"),
                "suffix_sha256": hashlib.sha256(SUFFIX.encode("utf-8")).hexdigest()[:16],
                "n_units": manifest.get("n_units"),
                "prompt_tokens": manifest.get("prompt_tokens"),
            }
            self.init_state(signature, manifest, calib_delta, session_baseline)
            est_per_req = int(manifest.get("prompt_tokens") or est_prompt) + 1
            async with self.lock:
                self.per_req_total = est_per_req
                self.save_state_locked()
            self.log.info(
                "prompt_ready prompt_tokens=%d completion_expected=1 per_req_est=%d payload_bytes=%d",
                est_per_req - 1,
                est_per_req,
                len(payload_bytes),
            )

            if not self.stop:
                try:
                    await self.cache_warmup(
                        session, payload_bytes, est_per_req, reason="startup"
                    )
                except OffpeakWindowClosed as e:
                    self.log.warning("startup warmup interrupted by window close: %s", e)
                    async with self.lock:
                        self.stop = True
                        self.stop_reason = "offpeak window closed"
                except ContextTooLong as e:
                    self.log.error("warmup context too long: %s — lower --input-tokens", e)
                    return 4
                except FatalAPIError as e:
                    self.log.error("warmup fatal API error: %s", e)
                    return 4

            preflight_info = None
            if not self.stop:
                preflight_info = await self.preflight_parallel(
                    session, payload_bytes, est_per_req
                )
                async with self.lock:
                    if preflight_info and preflight_info.get("window_closed"):
                        if self.args.wait_for_offpeak and not self.gate.skip:
                            self.batch_window_closed = True
                if (
                    not self.stop
                    and preflight_info
                    and preflight_info.get("ok", 0) > 0
                    and preflight_info.get("hit_pct", 100.0)
                    < 100.0 * float(self.args.warmup_min_hit_ratio)
                ):
                    self.log.warning(
                        "preflight_low_hit hit_pct=%.2f cached=%d miss=%d; "
                        "re-warming cache sequentially before burn",
                        preflight_info.get("hit_pct", 0.0),
                        preflight_info.get("hits", 0),
                        preflight_info.get("misses", 0),
                    )
                    try:
                        await self.cache_warmup(
                            session,
                            payload_bytes,
                            est_per_req,
                            reason="post_preflight_low_hit",
                        )
                    except OffpeakWindowClosed as e:
                        self.log.warning("post-preflight warmup interrupted by window close: %s", e)
                        async with self.lock:
                            self.stop = True
                            self.stop_reason = "offpeak window closed"
                    except (ContextTooLong, FatalAPIError) as e:
                        self.log.error("post-preflight warmup fatal: %r", e)
                        return 4

            if self.stop:
                self.log.info("burn_phase_skipped stop_reason=%s total=%d", self.stop_reason, self.total)
                await self.final_report(final=True)
                return 0 if self.total >= self.args.target_tokens else (
                    3 if self.stop_reason == "offpeak window closed" else 4
                )

            monitor_task = asyncio.create_task(self.api_monitor())
            warmer_task = asyncio.create_task(self.warmer(session, payload_bytes, est_per_req))
            rounds = 0
            first_round = True
            try:
                while not self.stop and self.total < self.args.target_tokens:
                    try:
                        await self.ensure_offpeak_window("round", block=True)
                    except OffpeakWindowClosed as e:
                        async with self.lock:
                            self.stop = True
                            self.stop_reason = "offpeak window closed"
                        self.log.info("main loop window close: %s", e)
                        break
                    async with self.lock:
                        idle_gap = time.monotonic() - self.last_ok
                        need_window_resume_warm = self.batch_window_closed
                        self.batch_window_closed = False
                    if (
                        (not first_round or need_window_resume_warm)
                        and self.args.warmup
                        and not self.stop
                        and (
                            need_window_resume_warm
                            or idle_gap >= float(self.args.cache_idle_warm_sec)
                        )
                    ):
                        reason = (
                            "window_resume" if need_window_resume_warm else "idle_gap"
                        )
                        try:
                            await self.cache_warmup(
                                session, payload_bytes, est_per_req, reason=reason
                            )
                        except OffpeakWindowClosed as e:
                            self.log.warning("warmup interrupted at window boundary: %s", e)
                            async with self.lock:
                                self.stop = True
                                self.stop_reason = "offpeak window closed"
                            break
                        except (ContextTooLong, FatalAPIError) as e:
                            self.log.error("idle/window warmup fatal: %r", e)
                            return 4
                        if self.stop:
                            break
                    first_round = False
                    await self.compute_slots()
                    if self.slots_left <= 0:
                        break
                    rounds += 1
                    if rounds == 1:
                        self.log.info(
                            "burn_start target=%d total_so_far=%d concurrency=%d tpm_cap=%d rpm_cap=%d "
                            "per_req_tokens=%d gate_skipped=%s batch_mode=one_request_per_worker",
                            self.args.target_tokens,
                            self.total,
                            self.args.concurrency,
                            self.args.tpm_cap,
                            self.args.rpm_cap,
                            est_per_req,
                            self.gate.skip,
                        )
                    if rounds > 100000:
                        self.log.error("burn loop exceeded 100000 rounds; stopping for safety")
                        async with self.lock:
                            self.stop = True
                            self.stop_reason = "safety round limit"
                        break
                    batch_workers = min(
                        self.args.concurrency, max(0, int(self.slots_left))
                    )
                    tasks = [
                        asyncio.create_task(
                            self.worker(session, payload_bytes, est_per_req, i)
                        )
                        for i in range(batch_workers)
                    ]
                    await asyncio.gather(*tasks)
                async with self.lock:
                    if not self.stop:
                        self.stop = True
                        if self.total >= self.args.target_tokens:
                            self.stop_reason = self.stop_reason or "target reached"
                        else:
                            self.stop_reason = self.stop_reason or "planned requests finished below target"
                    self.save_state_locked()
            finally:
                warmer_task.cancel()
                monitor_task.cancel()
                await asyncio.gather(warmer_task, monitor_task, return_exceptions=True)

            self.log.info(
                "burn_phase_end stop_reason=%s total=%d target=%d requests_ok=%d fail=%d 429=%d",
                self.stop_reason,
                self.total,
                self.args.target_tokens,
                self.ok,
                self.fail,
                self.http_429,
            )
            await self.final_report(final=True)
            return 0 if self.total >= self.args.target_tokens else 4


def parse_args():
    p = argparse.ArgumentParser(
        description="Ksyun minimum-cost token burner v4 (off-peak gate, cache-hit, exact 10B stop)"
    )
    p.add_argument("--env-file", default=ENV_FILE,
                   help="file containing keyID and Secretkey (never logged)")
    p.add_argument("--accesskey-file", default=ACCESSKEY_FILE,
                   help="root OpenAPI credentials for read-only price/stats checks")
    p.add_argument("--key-id", default="", help="override keyID from env file")
    p.add_argument("--api-key", default="", help="override model API key (or env KSC_API_KEY)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--target-tokens", type=parse_token_count, default=10_000_000_000,
                   help="stop once total tokens >= this (default 10b; accepts 990k/10m/10b)")
    p.add_argument("--input-tokens", type=parse_token_count, default=990_000,
                   help="prompt size in tokens, keep < 1M context (default 990k)")
    p.add_argument("--align-block", type=int, default=1024,
                   help="align prompt target down to multiple of this (0=off)")
    p.add_argument("--preflight-reqs", type=int, default=2,
                   help="parallel cache-hit check requests after sequential warm-up (0=off)")
    p.add_argument("--force-recalibrate", action="store_true",
                   help="ignore locked burn_manifest.json and re-probe prompt length")
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--tpm-cap", type=parse_token_count, default=0,
                   help="client-side TPM cap; 0=auto from model detail (min of requested and model Tpm). "
                        "model detail currently reports Tpm=5000000; empirical 429 threshold also ~5M/min")
    p.add_argument("--rpm-cap", type=parse_token_count, default=0,
                   help="client-side RPM cap; 0=auto from model detail (currently Rpm=500)")
    p.add_argument("--rate-safety-factor", type=float, default=0.98,
                   help="auto rate caps use model_limit * this factor (default 0.98)")
    p.add_argument("--ignore-model-rate-caps", action="store_true",
                   help="DANGEROUS: do not clamp --tpm-cap/--rpm-cap to DescribeModels limits")
    p.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True,
                   help="sequential cache warm-up probes before parallel traffic (default on)")
    p.add_argument("--cache-warm-wait", type=float, default=60.0,
                   help="seconds to wait after a cold/miss-heavy request for cache propagation")
    p.add_argument("--warmup-high-hit-reqs", type=int, default=2,
                   help="consecutive sequential probes required at >= --warmup-min-hit-ratio")
    p.add_argument("--warmup-min-hit-ratio", type=float, default=0.995,
                   help="minimum cached/(cached+miss) for a warm probe (default 0.995)")
    p.add_argument("--warmup-max-probes", type=int, default=8,
                   help="max sequential warm-up probes before continuing")
    p.add_argument("--cache-idle-warm-sec", type=float, default=300.0,
                   help="warm the cache sequentially after this many idle seconds (e.g. off-peak pause)")
    p.add_argument("--warm-every", type=int, default=240,
                   help="seconds without success before a cache-refresh request (0=off)")
    p.add_argument("--chars-per-token", type=float, default=1.97,
                   help="initial prompt-size estimate for the stored filler (1.97 measured for burn_filler.txt)")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--max-retries", type=int, default=6)
    p.add_argument("--throttle-wait", type=int, default=60,
                   help="base seconds to back off after a 429")
    p.add_argument("--offpeak-tz", default="Asia/Shanghai",
                   help="timezone used to interpret the key's IdleStartTime/IdleEndTime")
    p.add_argument("--offpeak-window-override", default="",
                   help="optional HH:MM:SS-HH:MM:SS window override for scheduling")
    p.add_argument("--wait-for-offpeak", action=argparse.BooleanOptionalAction, default=True,
                   help="wait until off-peak window before sending; pause if window closes")
    p.add_argument("--skip-offpeak-gate", action="store_true",
                   help="TEST ONLY: skip off-peak key/window enforcement (target capped)")
    p.add_argument("--max-test-tokens", type=parse_token_count, default=50_000_000,
                   help="safety cap for --skip-offpeak-gate (default 50m)")
    p.add_argument("--check-only", action="store_true",
                   help="read config/prices/gate and print plan; send no model requests")
    p.add_argument("--fresh", action="store_true",
                   help="archive an existing matching state and start a fresh job")
    p.add_argument("--log-file", default=os.path.join(BASE_DIR, "burn.log"))
    p.add_argument("--jsonl-log", default=os.path.join(BASE_DIR, "burn_requests.jsonl"))
    p.add_argument("--state-file", default=os.path.join(BASE_DIR, "burn_state.json"))
    p.add_argument("--summary-file", default=os.path.join(BASE_DIR, "burn_summary.json"))
    p.add_argument("--api-check-every", type=float, default=60.0,
                   help="seconds between QueryTokenData checks (0=off)")
    p.add_argument("--api-final-wait", type=float, default=120.0,
                   help="max seconds to poll for QueryTokenData to catch up to local totals (0=off)")
    p.add_argument("--api-final-poll", type=float, default=10.0,
                   help="seconds between final QueryTokenData catch-up polls")
    p.add_argument("--status-every-sec", type=float, default=15.0)
    p.add_argument("--dry-run-plan", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args()


def setup_logging(log_file: str) -> logging.Logger:
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    logger = logging.getLogger("ksyun_burner_v4")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def resolve_credentials(args, logger: logging.Logger):
    env_creds = parse_secret_env_file(args.env_file)
    key_id = args.key_id or env_creds.get("key_id") or ""
    api_key = ""
    source = "none"
    if args.api_key:
        api_key = args.api_key
        source = "cli --api-key"
    elif env_creds.get("api_key"):
        api_key = env_creds["api_key"]
        source = f"env_file {args.env_file}"
    elif os.environ.get("KSC_API_KEY"):
        api_key = os.environ["KSC_API_KEY"]
        source = "env KSC_API_KEY"
    if not key_id:
        logger.error("no key_id: expected keyID in %s or --key-id", args.env_file)
        return None
    if not api_key:
        logger.error(
            "no model API key: expected Secretkey in %s, --api-key, or KSC_API_KEY",
            args.env_file,
        )
        return None
    logger.info(
        "credentials key_id=%s key_fingerprint=%s secret_source=%s secret_logged=no",
        key_id,
        fingerprint(api_key),
        source,
    )
    return key_id, api_key


def prepare_context(args, logger, key_id):
    model = args.model
    api = AccountAPI(args.accesskey_file, logger)
    service_info = api.get_api_service()
    key_config = api.get_key_config(key_id)
    model_detail = api.get_model_detail_by_name(model)
    published_info = extract_published_prices(model_detail)
    bill_result = api.fetch_bill_prices(model)
    price_table = build_price_table(model, bill_result, published_info, logger)
    if published_info.get("restrictions"):
        logger.info(
            "model_restrictions %s",
            json.dumps(published_info["restrictions"], ensure_ascii=False),
        )
    return {
        "model": model,
        "api": api,
        "service_info": service_info,
        "key_config": key_config,
        "model_detail": model_detail,
        "published_info": published_info,
        "bill_result": bill_result,
        "price_table": price_table,
    }


def _as_int_or_zero(value) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def resolve_rate_limits(args, model_detail, logger: logging.Logger) -> tuple[int, int]:
    """Choose client-side TPM/RPM caps, defaulting to DescribeModels limits.

    DescribeModels currently reports Tpm=5,000,000 / Rpm=500 for
    deepseek-v4.1-flash-1017, and an empirical sequential probe hit HTTP 429
    'TPM Ratelimit' after ~5M tokens in one minute.  Defaulting to an automatic
    cap avoids hammering the endpoint if the account/model limit differs from
    expectations.  Explicit --tpm-cap/--rpm-cap still work; they are clamped to
    the model limits unless --ignore-model-rate-caps is set.
    """
    detail = model_detail or {}
    model_tpm = _as_int_or_zero(detail.get("Tpm"))
    model_rpm = _as_int_or_zero(detail.get("Rpm"))
    requested_tpm = _as_int_or_zero(args.tpm_cap)
    requested_rpm = _as_int_or_zero(args.rpm_cap)
    args.tpm_cap_requested = requested_tpm
    args.rpm_cap_requested = requested_rpm
    args.model_tpm = model_tpm
    args.model_rpm = model_rpm
    factor = max(0.05, min(1.0, float(args.rate_safety_factor)))

    def choose(requested: int, model_val: int, label: str) -> int:
        if model_val > 0 and not args.ignore_model_rate_caps:
            auto_cap = max(1, int(model_val * factor))
            if requested <= 0:
                return auto_cap
            if requested > auto_cap:
                logger.warning(
                    "%s_cap requested=%d exceeds model_limit=%d*%.2f=%d; "
                    "clamping effective cap to %d to avoid HTTP 429 "
                    "(use --ignore-model-rate-caps to override)",
                    label,
                    requested,
                    model_val,
                    factor,
                    auto_cap,
                    auto_cap,
                )
                return auto_cap
            return requested
        if requested > 0:
            return requested
        if model_val > 0:
            return max(1, int(model_val * factor))
        return 0

    effective_tpm = choose(requested_tpm, model_tpm, "tpm")
    effective_rpm = choose(requested_rpm, model_rpm, "rpm")
    args.tpm_cap = effective_tpm
    args.rpm_cap = effective_rpm
    logger.info(
        "rate_limit_resolved model_tpm=%s model_rpm=%s requested_tpm_cap=%d "
        "effective_tpm_cap=%d requested_rpm_cap=%d effective_rpm_cap=%d "
        "safety_factor=%.2f ignore_model_rate_caps=%s",
        model_tpm or "unknown",
        model_rpm or "unknown",
        requested_tpm,
        effective_tpm,
        requested_rpm,
        effective_rpm,
        factor,
        args.ignore_model_rate_caps,
    )
    return effective_tpm, effective_rpm


def log_plan(args, logger: logging.Logger, price_table: dict, gate: OffpeakGate, model: str) -> None:
    target = args.target_tokens
    aligned = args.input_tokens
    block = args.align_block
    if block > 0 and aligned >= block:
        aligned = (aligned // block) * block
    per_req = aligned + 1
    reqs = (target + per_req - 1) // per_req if per_req > 0 else 0
    if gate.skip:
        expected_mode = gate.billing_mode()
    else:
        expected_mode = (
            "offpeak" if (gate.idle_enabled and gate.model_offpeak and gate.window) else "normal"
        )
    prices = price_table[expected_mode]
    first_miss = min(aligned, target)
    hits = max(0, target - first_miss)
    cost_est = (
        first_miss * prices["miss"]["per_million"]
        + hits * prices["hit"]["per_million"]
        + reqs * prices["out"]["per_million"]
    ) / 1e6
    theoretical_hit = target * prices["hit"]["per_million"] / 1e6
    logger.info(
        "plan model=%s target=%d expected_billing_mode=%s input_tokens=%d aligned_input=%d "
        "per_req_est=%d planned_requests~%d first_miss~%d hits~%d",
        model, target, expected_mode, args.input_tokens, aligned, per_req, reqs, first_miss, hits,
    )
    logger.info(
        "plan cost_est=%.4f CNY at %s contract prices (hit=%.4f miss=%.4f out=%.4f CNY/1M) "
        "| theoretical_100pct_hit=%.4f CNY | at published hit price=%.4f CNY",
        cost_est,
        expected_mode,
        prices["hit"]["per_million"],
        prices["miss"]["per_million"],
        prices["out"]["per_million"],
        theoretical_hit,
        target * price_table["published"]["hit"]["per_million"] / 1e6,
    )
    time_notes = []
    est_minutes = []
    if args.tpm_cap > 0:
        mins = target / args.tpm_cap
        est_minutes.append(mins)
        time_notes.append(f"tpm_min~{mins:.1f} ({mins / 60.0:.2f} h)")
    if args.rpm_cap > 0 and reqs:
        mins = reqs / args.rpm_cap
        est_minutes.append(mins)
        time_notes.append(f"rpm_min~{mins:.1f} ({mins / 60.0:.2f} h)")
    logger.info(
        "plan time_estimate minutes: %s (effective caps tpm=%d rpm=%d concurrency=%d; "
        "model_tpm=%s model_rpm=%s)",
        ", ".join(time_notes) if time_notes else "unlimited",
        args.tpm_cap,
        args.rpm_cap,
        args.concurrency,
        getattr(args, "model_tpm", 0) or "unknown",
        getattr(args, "model_rpm", 0) or "unknown",
    )
    if gate.window is not None and est_minutes:
        start_s = seconds_of_day(gate.window[0])
        end_s = seconds_of_day(gate.window[1])
        window_s = (end_s - start_s) % 86400
        if window_s == 0:
            window_s = 86400
        window_min = window_s / 60.0
        est_min = max(est_minutes)
        windows_needed = est_min / window_min if window_min > 0 else 0.0
        logger.info(
            "plan offpeak_window duration_min=%.1f tpm_eta_min=%.1f windows_needed=%.2f "
            "note=script waits for each off-peak window, resumes state, and re-warms cache "
            "after long pauses",
            window_min,
            est_min,
            windows_needed,
        )
        if windows_needed > 1.01:
            logger.warning(
                "plan_time_exceeds_one_offpeak_window est_min=%.1f window_min=%.1f "
                "windows_needed=%.2f -> burn will span multiple off-peak windows/days",
                est_min,
                window_min,
                windows_needed,
            )


_ACTIVE_BURNER = None


async def async_main(args, logger: logging.Logger, key_id: str, api_key: str, prep: dict) -> int:
    global _ACTIVE_BURNER
    model = prep["model"]
    gate = OffpeakGate(args, logger, prep["key_config"], prep["service_info"])
    passed = gate.evaluate(model)
    resolve_rate_limits(args, prep.get("model_detail"), logger)
    window_info = gate.describe_window()
    logger.info("offpeak_window %s", json.dumps(window_info, ensure_ascii=False))
    log_plan(args, logger, prep["price_table"], gate, model)

    if args.check_only:
        logger.info(
            "check_only completed gate_passed=%s skip_offpeak_gate=%s model=%s no_model_requests_sent=true",
            passed, args.skip_offpeak_gate, model,
        )
        return 0 if (passed or args.skip_offpeak_gate) else 2

    if args.skip_offpeak_gate:
        if args.target_tokens > args.max_test_tokens:
            logger.error(
                "refusing --skip-offpeak-gate with target=%d > max_test_tokens=%d; "
                "real burns must pass the off-peak gate",
                args.target_tokens, args.max_test_tokens,
            )
            return 2
        logger.warning(
            "TEST MODE: --skip-offpeak-gate is set; target=%d <= max_test_tokens=%d; "
            "model requests may be billed at normal (busy) price; "
            "offpeak gate checks passed=%s",
            args.target_tokens, args.max_test_tokens, passed,
        )
    else:
        if not passed:
            return 2
        if gate.window is None:
            logger.error("offpeak gate passed but window is not configured; refusing to send")
            return 2
        if not gate.in_window():
            if not args.wait_for_offpeak:
                logger.error(
                    "outside off-peak window now=%s window=%s and --no-wait-for-offpeak set; "
                    "refusing to send model requests",
                    window_info["now_local"],
                    json.dumps(window_info, ensure_ascii=False),
                )
                return 3
            nxt, wait_s = gate.wait_info()
            logger.info(
                "startup_wait outside off-peak window now_local=%s next_start=%s wait_s=%.0f "
                "action=wait before any model request",
                window_info["now_local"],
                nxt.isoformat(timespec="seconds"),
                wait_s,
            )

    burner = Burner(
        args, logger, prep["api"], prep["price_table"], gate, key_id, model, api_key
    )
    _ACTIVE_BURNER = burner
    try:
        return await burner.run()
    finally:
        burner.close()


def main() -> int:
    global _ACTIVE_BURNER
    args = parse_args()
    logger = setup_logging(args.log_file)
    logger.info("===== ksyun token burner v4 start wall=%s =====", now_iso())
    logger.info(
        "startup model=%s target=%d input_tokens=%d align_block=%d preflight_reqs=%d "
        "concurrency=%d tpm_cap=%d rpm_cap=%d warm_every=%d timeout=%d max_retries=%d throttle_wait=%d",
        args.model, args.target_tokens, args.input_tokens, args.align_block,
        args.preflight_reqs, args.concurrency, args.tpm_cap, args.rpm_cap,
        args.warm_every, args.timeout, args.max_retries, args.throttle_wait,
    )
    logger.info(
        "startup offpeak_tz=%s offpeak_window_override=%r wait_for_offpeak=%s "
        "skip_offpeak_gate=%s check_only=%s fresh=%s max_test_tokens=%d api_check_every=%.0f",
        args.offpeak_tz, args.offpeak_window_override, args.wait_for_offpeak,
        args.skip_offpeak_gate, args.check_only, args.fresh, args.max_test_tokens,
        args.api_check_every,
    )
    logger.info(
        "startup files log=%s jsonl=%s state=%s summary=%s manifest=%s filler=%s env_file=%s accesskey_file=%s",
        args.log_file, args.jsonl_log, args.state_file, args.summary_file,
        MANIFEST_FILE, FILLER_FILE, args.env_file, args.accesskey_file,
    )

    creds = resolve_credentials(args, logger)
    if not creds:
        logger.error("credential resolution failed; exiting")
        return 2
    key_id, api_key = creds
    prep = prepare_context(args, logger, key_id)
    try:
        rc = asyncio.run(async_main(args, logger, key_id, api_key, prep))
    except KeyboardInterrupt:
        logger.warning("keyboard_interrupt received; partial state preserved at %s", args.state_file)
        rc = 130
        b = _ACTIVE_BURNER
        if b is not None:
            try:
                summary = b.build_summary(final=False)
                b.log_summary(summary)
                atomic_write_json(args.summary_file, summary)
            except Exception as e:  # noqa: BLE001
                logger.warning("partial summary failed: %r", e)
    logger.info("===== ksyun token burner v4 end rc=%s wall=%s =====", rc, now_iso())
    return rc


if __name__ == "__main__":
    sys.exit(main())





