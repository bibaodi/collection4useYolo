# Ksyun 10B Token Burn — 2026-12-29 Off-Peak Run

## Overview

| Item | Value |
|---|---|
| Date | 2026-12-29 (Asia/Shanghai) |
| Goal | Consume **10,000,000,000 tokens** while minimizing cost |
| Model | `deepseek-v4.1-flash-1017` |
| Key ID | `API-KEY-1335255978950905856` (`test-02-support-off-peak`) |
| Project | `127860` / `ksyun-trial` (root account `2000192131`) |
| Billing mode | Off-peak only |
| Off-peak window used | `18:00:00–23:59:59` |
| Result | **Target reached and independently verified** |
| Admin API total | **10,001,767,800 tokens** |
| Local burner total | **10,000,789,632 tokens** |
| Actual cost | **≈ ¥68.86 CNY** (19:00–20:00 bill row still pending at time of writing) |

## Final Result

| Metric | Value |
|---|---:|
| Local total tokens | 10,000,789,632 |
| Admin `QueryTokenData` total | 10,001,767,800 |
| Input tokens (admin) | 10,001,757,575 |
| Output tokens (admin) | 10,225 |
| Cache-hit tokens (admin) | 9,992,736,384 |
| Cache-miss tokens (admin) | 8,044,777 |
| Cache-hit ratio | **99.9196%** (local summary) |
| Successful requests | 10,224 |
| Failed requests | 0 |
| HTTP 429s handled | 9 |
| Stop reason | `target reached` |
| Burner exit code | `0` |
| Duration | 18:03:17 → 19:51:12 (~107 min 55 s) |
| Admin total vs local total | +978,168 = one extra request (in-flight/API accounting) |

The admin `QueryTokenData` check passed on the first attempt:

```text
admin_query rows_found=1 raw_total=10001767800 baseline_total=0 \
  job_total=10001767800 target=10000000000 reached=True
ADMIN_VERIFY PASS attempt=1 job_total=10001767800 >= target=10000000000 burner_rc=0
```

## Price Check

### Published list prices (CNY / 1M tokens)

| Token type | List price |
|---|---:|
| Input — cache miss | 2.00 |
| Input — cache hit | 0.04 |
| Output | 8.00 |

`tools/ksyun-startflow-fee` uses these list prices for its `estimated_cost` field.
They are **not** the contract prices billed for this job.

### Contract prices observed in item bills

| Mode | Bill discount | Cache miss (¥/1M) | Cache hit (¥/1M) | Output (¥/1M) |
|---|---:|---:|---:|---:|
| Normal | 0.50 | 1.00 | 0.02 | 4.00 |
| Off-peak (12:00 bill) | 0.26 | 0.52 | 0.0104 | 2.08 |
| Off-peak (18:00 bill, this burn) | **0.165** | **0.33** | **0.0066** | **1.32** |

Official item bill prices are expressed per **千Token**:

- cache hit: `0.0000066` CNY/千Token
- cache miss: `0.00033` CNY/千Token
- output: `0.00132` CNY/千Token

### Actual cost on this key

Posted item bills currently available (as of 2026-12-29 19:55; bills lag ~1–2 h):

| Bill hour | Status | Details | Amount |
|---|---|---:|---:|
| 12:00–13:00 | posted | early test requests; off-peak discount 0.26 | ¥0.63 |
| 18:00–19:00 | posted | hit 5,084,904.832k + miss 6,454.403k + output 5.205k; discount 0.165 | **¥35.70** |
| 19:00–20:00 | **pending** | expected at the same 18:00 contract rate | **≈ ¥32.53** |
| **Total** | | | **≈ ¥68.86** |

18:00-hour official bill breakdown:

| Type | Quantity (千Token) | Unit price | Amount |
|---|---:|---:|---:|
| Cache hit | 5,084,904.832 | 0.0000066 | ¥33.56 |
| Cache miss | 6,454.403 | 0.00033 | ¥2.13 |
| Output | 5.205 | 0.00132 | ¥0.01 |
| **Hour total** | | | **¥35.70** |

The 19:00-hour estimate uses the logged quantities for 19:00–19:51
(hit 4,896,095.104k, miss 608.898k, output 5.006k) at the 18:00
contract rate, plus the one extra in-flight request:
`32.314 + 0.201 + 0.007 + ~0.006 ≈ ¥32.53`.

> Final exact total will be confirmed once the 19:00–20:00 bill row posts.
> Per-line bill amounts are rounded to 2 decimals.

### Why the repo app's numbers differ

The report app was run for 2026-12-29 into
`../ksyun-startflow-fee/result-output-burn-261229/`:

| App field | Value | Interpretation |
|---|---:|---|
| `estimated_cost` | ¥415.876809 | Uses **published list prices**, not contract discount — overstates actual cost |
| `official_cost` / `allocated_cost` | ¥47.310920 | **Incomplete pro-rata allocation**: bills only posted through 18:00, and `QueryItemBills` has no KeyId, so root-account official cost is spread across keys by estimated cost |
| Overall report estimated cost | ¥465.849435 | All accounts/products, list-price estimate |
| Overall product consume | ¥62.370000 | Account-level official snapshot at report time, not final and not key-attributed |

Key-level **token usage is exact** (`QueryTokenData` supports `KeyId`); key-level
official bill amount is not directly available because item bills omit KeyId.
For this job, the posted 18:00 item bill directly confirms the contract rate
applied to the burn traffic.

## Configuration

### Burner

| Setting | Value |
|---|---|
| Script | `ksyun-token-burner-deepseek-v4-1-flash-1017_v4.py` |
| Wrapper | `scheduled_run_1807.py` |
| Target | `10,000,000,000` tokens (hard requirement) |
| Input sizing | `--input-tokens 990k` → aligned 989,184 |
| Prompt | `burn_filler.txt`, 48,154 chars, sha256 prefix `ded4ea46cbc00dd4` |
| Manifest | 40 units → **978,167 prompt tokens** |
| Per-request output | 1 token → **978,168 total tokens/request** |
| Cache window | Hit 977,920 or 978,048; miss 247 or 119 tokens/request |
| Request count for 10B | ~10,223 requests |
| Model limit (`DescribeModels`) | TPM 100,000,000 / RPM 2,000 |
| Effective limiter | TPM 98,000,000 / RPM 1,960 (0.98 safety factor) |
| Off-peak override | `--offpeak-window-override 18:00:00-23:59:59` |
| Final API wait | `--api-final-wait 300` |

### Daily off-peak / peak schedule

- **Off-peak:** 00:00–08:59, 12:00–14:00, 18:00–23:59
- **Peak:** 09:00–12:00, 14:00–18:00

All requests in this run were inside off-peak.

### Burner safety features used

- Sequential cache warm-up probes; require ≥99.5% hit ratio on consecutive probes.
- 60 s propagation wait after any miss-heavy response.
- Parallel preflight only after sequential warm-up succeeds.
- One-request-per-worker pacing; HTTP 429 backoff using
  `x-tokenratelimit-reset`.
- Resumable state (`burn_state.json`) and locked manifest (`burn_manifest.json`).
- Optional final `QueryTokenData` reconciliation loop.

## Timeline

| Time (Asia/Shanghai) | Event |
|---|---|
| 2026-12-29 11:51:39 | Key `API-KEY-1335255978950905856` created |
| 12:03:17 | Early test/start on this key; interrupted after 13 logged requests (~12.7M tokens) to wait for TPM raise |
| 13:48 | Scheduled wrapper prepared |
| 13:51 | Schedule updated with off-peak override `18:00:00–23:59:59` |
| 18:03:17 | Final burn launched immediately (scheduled `at` job canceled) |
| 19:50:16 | Last logged request (`10,224` requests) |
| 19:51:12 | Burner exit `rc=0`; `burn_summary.json` written |
| 19:51:13 | Admin `QueryTokenData` verification passed: `10,001,767,800 >= 10,000,000,000` |

## Commands

### Launch / wrapper

```bash
cd tools/261228-token_burner_ksyun-starflow
python -u scheduled_run_1807.py
```

The wrapper invokes:

```bash
python -u ksyun-token-burner-deepseek-v4-1-flash-1017_v4.py \
  --target-tokens 10b \
  --input-tokens 990k \
  --offpeak-window-override 18:00:00-23:59:59 \
  --api-final-wait 300
```

### Check-only (no model traffic)

```bash
python ksyun-token-burner-deepseek-v4-1-flash-1017_v4.py --check-only
```

### Cost / usage report by key

```bash
cd tools/ksyun-startflow-fee
python main.py --date 2026-12-29 --config accesskey.txt \
  --output-dir result-output-burn-261229 --refresh-cache
```

Re-run the same command after the 19:00–20:00 bill posts to obtain the final
official/allocated snapshot.

## Artifacts

### Burner directory (`tools/261228-token_burner_ksyun-starflow/`)

| File | Contents |
|---|---|
| `ksyun-token-burner-deepseek-v4-1-flash-1017_v4.py` | Production burner |
| `scheduled_run_1807.py` | Launch wrapper + independent admin verification |
| `sched_1807.log` | Schedule/launch/verification log (contains `ADMIN_VERIFY PASS`) |
| `burn.log` | Main burner log |
| `burn_console.log` | Combined console log from wrapper |
| `burn_requests.jsonl` | Per-request usage records (10,224 lines) |
| `burn_state.json` | Final resumable state |
| `burn_summary.json` | Final summary counters, off-peak split, cost estimate, API totals |
| `burn_manifest.json` | Locked prompt manifest |
| `burn_filler.txt` | Prompt filler text |
| `burn_plan_and_findings.md` | Earlier planning/test findings |
| `token-for-burner-only.env` | Burner key credentials (contains secret — do not print) |

### Cost report (`tools/ksyun-startflow-fee/result-output-burn-261229/`)

| File | Contents |
|---|---|
| `api_key_daily.csv` | Per-key daily estimated/official/allocated costs |
| `token_usage.csv` | Exact per-key/model token usage (`QueryTokenData`) |
| `reconciled_daily.csv` | Reconciled daily cost rows |
| `item_bills.csv` | Raw itemised bills for the day (no KeyId) |
| `product_consume.csv` | Product-level official consumption |
| `summary.json` | Report summary metadata and totals |
| `run.log` | Report generation log |

## Verification Notes

- Completion was checked independently by `scheduled_run_1807.py` after the
  burner exited, querying `QueryTokenData` for the key/model across all days
  from the saved baseline and requiring `job_total >= 10,000,000,000`.
- The first request at 12:03 had a cold cache miss; the final 18:03 run found
  the cache warm (both warm-up probes ~99.988% hit, preflight 99.99%).
- Bill dates lag; the report snapshot at 19:51 had `product_consume` total
  ¥62.37 while the latest item bill hour was 18:00. The 19:00 hour is expected
  to post later.

## Security Notes

- Never print, copy, or log the burner API secret from
  `token-for-burner-only.env` or the root access key/secret from
  `../ksyun-startflow-fee/accesskey.txt`.
- Only the key ID is shared in this README.
- `DescribeApikeys.KeyValue` is never serialized or logged; logs retain only
  whitelisted non-secret fields.
- The root access key is used read-only for price, token-statistics, and bill
  queries.
