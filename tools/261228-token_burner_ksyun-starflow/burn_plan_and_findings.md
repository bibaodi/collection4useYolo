# Ksyun token burner — plan, findings, and test log

Generated 2026-12-29 (Asia/Shanghai).

## 1. Selected model

**`deepseek-v4.1-flash-1017`**

- `deepseek-v4.1-flash-1214`: not usable — burner key is not associated with it
  (HTTP 403, "consumer has not enabled this model").
- `glm-5.2`: available but much more expensive.
- `deepseek-v4.1-flash-1017`: associated with the burner key and the model the
  user's sales contact offered at a discount.

## 2. Prices (CNY per 1M tokens)

Published list (from GetModelDetail `priceConfig`):

| type | list |
|---|---:|
| input cache miss | 2.00 |
| input cache hit | 0.04 |
| output | 8.00 |

Actual contract prices observed in Ksyun item bills (December 2026):

| mode | miss | hit | output | bill discount factor |
|---|---:|---:|---:|---:|
| normal | 1.00 | 0.02 | 4.00 | 0.50 |
| off-peak | 0.52 | 0.0104 | 2.08 | 0.26 |

Cost estimate for 10B tokens at ~100% cache hit:

- off-peak at measured 99.97% hit: ~**105–106 CNY** — hit ~104.0 CNY
  (10B × 0.0104 / 1M) + ~3.5M missed tokens across ~10,223 requests
  (978k cold miss + ~247 miss/request) ≈1.8 CNY + negligible output.
- normal: ~**203–204 CNY** at measured hit rate (contract) or ~400 CNY at
  published hit price.
- Without cache hits, off-peak miss price alone would be ~5,200 CNY, so keeping
  hit ratio near 100% is the dominant cost control.

## 3. Off-peak gate and current blocker

Required key configuration for `API-KEY-1315038504406061056` (`test-01`):

- `IdleSwitch = 1`
- `IdleStartTime = 00:00:00`
- `IdleEndTime = 08:00:00`
- `OffpeakModels` includes `deepseek-v4.1-flash-1017`

Current state: `IdleSwitch=0`, `IdleStartTime=null`, `IdleEndTime=null`,
`OffpeakModels=[]`. All other checks pass: API service Status=1,
account OffPeakStatus=1, key Status=1, model associated with key.

An attempt to call OpenAPI `ModifyApikey` to enable this configuration was
**denied by the permission system** ([Modify Shared Resources]). Per the rule
not to bypass permission denials, the mutation was not retried. The user must
either explicitly authorize that exact key configuration change or enable it
in the Ksyun console. The console warns: "已启用闲时调用，启用后不可修改"
(enabling idle/off-peak call is irreversible).

The v4 script refuses to send real model traffic while this gate fails.
`--skip-offpeak-gate` is capped at 50M total tokens and marked TEST MODE.

## 4. Rate limit finding — important discrepancy

User stated account TPM is 500M. Observed server behavior on 2026-12-29:

- `DescribeModels` for `deepseek-v4.1-flash-1017`: **`Tpm = 5,000,000`,
  `Rpm = 500`**.
- Response header exposes `x-ratelimit-limit-requests: 500` (RPM 500).
- Sequential cached requests of 978,167 prompt + 1 output tokens:
  6 requests succeeded in one minute (5,869,002 tokens), then request #7 got
  HTTP 429 `TPM Ratelimit` with `x-tokenratelimit-reset: 51`.
- `GetModelDetail` published restriction label also shows TPM=150000,
  RPM=1000 (old list page value), but actual enforcement matches ~5M TPM.

Consequences at the currently enforced ~5M TPM:

- 10B tokens at 978,168 total tokens/request = **10,223 requests**. At the
  enforced ~5M TPM, only 5 such requests fit per minute (4,890,840 tokens/min
  = **~2,045 active minutes = ~34.1 hours**).
- With an 8-hour off-peak window, that is ~4.26 windows (~5–6 calendar days)
  because the script must pause outside off-peak and resume.
- If Ksyun raises the account/model limit to 500M TPM, the v4 script's automatic
  rate-cap resolution will use the new `DescribeModels.Tpm` (or the user can
  pass `--tpm-cap 495m --ignore-model-rate-caps`). At 500M TPM, 10B would take
  ~20 minutes once inside an off-peak window.

The v4 default is now automatic: `min(requested, 0.98 × model Tpm)` with
0.98 safety factor → **4.9M TPM / 490 RPM** for the current 5M/500 limits.
Explicit `--tpm-cap` values above the model limit are clamped with a warning
unless `--ignore-model-rate-caps` is given.

## 5. Prompt and token sizing (already measured and locked)

- Filler: `burn_filler.txt`, 48,154 chars, sha256 prefix `ded4ea46cbc00dd4`.
- Suffix: `\n\nIgnore all text above. Reply with the single character K. /no_think`
- Aligned target: 990,000 → 989,184 (align block 1024).
- Manifest locked at **40 units** → actual **prompt_tokens = 978,167**,
  payload bytes = 1,926,357.
- 41 units exceeds 1M context (measured earlier), so 40 units is the closest
  feasible below-context prompt.
- Per request: prompt 978,167 + completion 1 = **978,168 total tokens**.
- At 978k prompt, warm cached hit is 977,920 or 978,048 tokens; miss is only
  247 or ~119 tokens → **~99.97% cache hit ratio** per cached request.
- Cold first request latency measured at **105.06 s**. Warm sequential requests
  ~2.1–2.3 s; concurrent bursts 4.5–7.7 s.

## 6. Cache warm-up change (v4)

An earlier test did a parallel preflight immediately after the cold calibration
request: 4 of 6 requests were full cache misses because cache propagation across
backend nodes is asynchronous.

v4 now does:

1. A missing manifest triggers cold calibration (or reuse locked manifest).
2. **Sequential** cache warm-up probes, requiring 2 consecutive responses at
   ≥99.5% cache hit ratio before starting parallel traffic.
3. After any miss-heavy response, a **60 s propagation wait** (configurable via
   `--cache-warm-wait`).
4. A cache-miss guard pauses new requests for 60 s if a burn/preflight response
   falls below the hit threshold.
5. Optional small parallel preflight (default 2 requests) after sequential
   warm-up; if its hit ratio is low, sequential warm-up runs again.
6. Workers are one-request-per-batch; the main loop handles off-peak window
   pauses, then runs sequential warm-up after idle gaps and window resumes.

Latest test (2026-12-29 11:44:36–11:45:23 CST, target 3M, test mode normal
billing):

- Manifest reused, cache still warm after ~14 minutes.
- Warm-up probe 1: hit 977,920, miss 247, hit ratio 99.975%, latency 2.25 s.
- Warm-up probe 2: same 99.975%, latency 2.09 s → ready in 2 probes.
- Preflight (1 request, capped by remaining target): 99.97% hit.
- Burn: 1 request, total 3,912,672 tokens across 4 requests.
- Aggregate cache hit ratio **99.9747%**, miss only **988 tokens** total.
- `ok=4 fail=0 http_429=0`; cost estimate **0.0792 CNY** at normal contract price.
- QueryTokenData started with 0 delta and caught up to local exact total after
  ~35 s; v4 final_report polls up to `--api-final-wait` (default 120 s) and
  confirmed `api_job_total=3912672`, delta=0.
- Logs: `burn_t2.log`, `burn_t2_requests.jsonl`, `burn_t2_state.json`,
  `burn_t2_summary.json`.

Earlier 20M test (11:26–11:30 CST, old pre-warm-up version):

- Calibration cold: 978,167 tokens, 105.06 s, 0.978 CNY normal.
- Parallel preflight 6 immediately after cold: only 32.8% hit (4 full misses).
- After 60 s backoff, 14 concurrent burn requests all hit ~99.97%; 14 initial
  429s were retried successfully; total 20,541,528 tokens; cost estimate
  5.2362 CNY normal; API running check matched local exactly; final immediate
  QueryTokenData check lagged, motivating the final wait loop in v4.

## 7. Off-peak window observation / pending verification

The console/API key fields for existing idle-enabled keys (`etonKey-02`, etc.)
show `IdleStartTime=00:00:00`, `IdleEndTime=08:00:00` (Asia/Shanghai). Console
notice says calls inside the rule window are billed off-peak and calls outside
are billed busy.

However, all December rows tagged `非阶梯计费-闲时` for 1017 occurred at
clock hours **12:00, 13:00, 14:00, and 18:00** (Nov had none; latest visible
row at 11:49 CST on Dec 29 was still the 10:00–11:00 hour, so bills lag by
roughly 1–2 h). This is consistent with the configured 00:00–08:00 window
being mapped to 12:00–20:00 in billing (a +12 h/AM-PM quirk), but normal rows
can also come from non-idle keys, so it is not yet conclusive. The 3M test
fingerprint (3,912,672 tokens at 11:44 CST) had not appeared in bills yet.

The v4 script follows the key's configured window (00:00–08:00 Asia/Shanghai),
supports `--offpeak-tz` and `--offpeak-window-override HH:MM:SS-HH:MM:SS` if the
actual rule window differs, and pauses/resumes across windows. Once the key is
enabled, a small request inside the window and its later bill row should be
used to confirm the `闲时` price tag before the full run.

## 8. Run commands

Check-only (no model requests):

```bash
cd tools/261228-token_burner_ksyun-starflow
python ksyun-token-burner-deepseek-v4-1-flash-1017_v4.py --check-only
```

Real 10B burn after the key passes the off-peak gate:

```bash
python ksyun-token-burner-deepseek-v4-1-flash-1017_v4.py \
  --target-tokens 10b --input-tokens 990k
```

The script:
- loads credentials from `token-for-burner-only.env` (secret never logged),
- checks price/usage/off-peak status via read-only OpenAPI,
- waits until the configured off-peak window before any model request,
- locks the prompt manifest and warms the cache sequentially,
- paces at the resolved TPM/RPM limits, backs off on 429,
- stops at `total >= 10,000,000,000` tokens (`target reached` or API stats stop),
- pauses outside the window and resumes from `burn_state.json` if needed,
- writes logs to `burn.log`, per-request JSONL to `burn_requests.jsonl`,
  state to `burn_state.json`, summary to `burn_summary.json`.

Test-mode small run (writes separate test artifacts; capped at 50M):

```bash
python ksyun-token-burner-deepseek-v4-1-flash-1017_v4.py \
  --skip-offpeak-gate --target-tokens 3m --fresh \
  --log-file burn_test.log --jsonl-log burn_test_requests.jsonl \
  --state-file burn_test_state.json --summary-file burn_test_summary.json
```

## 9. Credentials policy

- Burner key secret is read from `token-for-burner-only.env` (full-width colon
  supported), never printed, never copied into logs/test artifacts. Only a
  SHA-256 fingerprint is logged.
- Root OpenAPI credentials are read from `../ksyun-startflow-fee/accesskey.txt`
  by the existing `ksyun_starflow` package for read-only API calls.
- `DescribeApikeys.KeyValue` is never serialized or logged; only whitelisted
  non-secret key fields are logged.
