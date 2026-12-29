#!/usr/bin/env python3
"""Run the scheduled 2026-12-29 18:07 off-peak burn and verify >=10B via admin API.

- Starts the v4 burner in resume mode (keeps existing burn_state.json).
- Uses an 18:00-23:59:59 scheduling override, matching today's off-peak range
  (daily peak ranges: 09:00-12:00 and 14:00-18:00; off-peak: 18:00-24:00,
  00:00-09:00, 12:00-14:00).
- After the burner exits, independently polls QueryTokenData for the burner
  key/model across all days since the saved baseline and requires
  job_total >= 10,000,000,000.
- Never prints or logs the API secret.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parent
BURNER = BASE / "ksyun-token-burner-deepseek-v4-1-flash-1017_v4.py"
CONSOLE_LOG = BASE / "burn_console.log"
SCHED_LOG = BASE / "sched_1807.log"
STATE_FILE = BASE / "burn_state.json"
ENV_FILE = BASE / "token-for-burner-only.env"
FEE_DIR = BASE.parent / "ksyun-startflow-fee"
ACCESSKEY_FILE = FEE_DIR / "accesskey.txt"
TARGET = 10_000_000_000
MODEL = "deepseek-v4.1-flash-1017"
BEIJING = ZoneInfo("Asia/Shanghai")
TZ = "Asia/Shanghai"


def log(msg: str) -> None:
    line = f"{dt.datetime.now(BEIJING).isoformat(timespec='seconds')} {msg}"
    with open(SCHED_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()


def read_key_id() -> str:
    for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
        norm = raw.strip().replace("：", ":")
        low = norm.lower()
        if low.startswith("keyid"):
            return norm.split(":", 1)[1].strip()
    raise RuntimeError("keyID line not found in env file")


def day_bounds_ms(day: dt.date) -> tuple[int, int]:
    start = dt.datetime(day.year, day.month, day.day, 0, 0, 0, tzinfo=BEIJING)
    end = start + dt.timedelta(days=1) - dt.timedelta(milliseconds=1)
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)


def verify_admin_total(key_id: str, start_date: dt.date, baseline_total: int) -> int:
    sys.path.insert(0, str(FEE_DIR))
    from ksyun_starflow.client import KsyunClient
    from ksyun_starflow.config import load_config_file
    from ksyun_starflow.endpoints import query_token_data

    cfg = load_config_file(ACCESSKEY_FILE)
    client = KsyunClient(
        cfg["access_key"],
        cfg["secret_key"],
        cfg.get("region") or "cn-beijing-6",
        "aicp",
        "https://aicp.api.ksyun.com",
        timeout=30.0,
        retries=2,
    )
    today = dt.datetime.now(BEIJING).date()
    raw_total = 0
    rows_found = 0
    day = start_date
    while day <= today:
        s, e = day_bounds_ms(day)
        rows = query_token_data(
            client, start_ms=s, end_ms=e, key_id=key_id, group_by="model"
        )
        for r in rows:
            if r.get("GroupByValue") == MODEL or r.get("ModelName") == MODEL:
                raw_total += int(r.get("TotalToken") or 0)
                rows_found += 1
        day += dt.timedelta(days=1)
    job_total = raw_total - baseline_total
    log(
        f"admin_query rows_found={rows_found} raw_total={raw_total} "
        f"baseline_total={baseline_total} job_total={job_total} target={TARGET} "
        f"reached={job_total >= TARGET}"
    )
    return job_total


def main() -> int:
    log("scheduler_wrapper_start")
    cmd = [
        sys.executable,
        "-u",
        str(BURNER),
        "--target-tokens", "10b",
        "--input-tokens", "990k",
        "--offpeak-window-override", "18:00:00-23:59:59",
        "--api-final-wait", "300",
    ]
    log(
        "launch_command target=10000000000 input_tokens=990000 "
        "offpeak_window=18:00:00-23:59:59 api_final_wait=300 resume_state=true"
    )
    with open(CONSOLE_LOG, "a", encoding="utf-8") as console:
        rc = subprocess.call(cmd, cwd=str(BASE), stdout=console, stderr=subprocess.STDOUT)
    log(f"burner_exit rc={rc}")

    # Load baseline/start date from the saved state so the admin check matches
    # the burner's job-level accounting.
    try:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        log(f"state_read_error {type(e).__name__}: {e}")
        return 6
    baseline = state.get("api_baseline") or {}
    baseline_total = int(baseline.get("TotalToken") or 0) if state.get("api_baseline_available") else 0
    start_date_str = state.get("api_start_date") or dt.datetime.now(BEIJING).date().isoformat()
    start_date = dt.date.fromisoformat(start_date_str)
    key_id = read_key_id()
    log(
        f"admin_verify_begin key_id={key_id} model={MODEL} "
        f"start_date={start_date.isoformat()} baseline_total={baseline_total}"
    )

    # Bills/stats can lag; poll up to 30 minutes after the burner exits.
    last_error = None
    for attempt in range(1, 61):
        try:
            job_total = verify_admin_total(key_id, start_date, baseline_total)
            last_error = None
            if job_total >= TARGET:
                log(
                    f"ADMIN_VERIFY PASS attempt={attempt} job_total={job_total} "
                    f">= target={TARGET} burner_rc={rc}"
                )
                return 0
        except Exception as e:  # noqa: BLE001
            last_error = repr(e)
            log(f"admin_query_error attempt={attempt} error={last_error}")
        log(f"admin_verify_wait attempt={attempt} sleep_s=30")
        time.sleep(30)

    log(f"ADMIN_VERIFY FAIL last_error={last_error} burner_rc={rc}")
    return 5


if __name__ == "__main__":
    sys.exit(main())
