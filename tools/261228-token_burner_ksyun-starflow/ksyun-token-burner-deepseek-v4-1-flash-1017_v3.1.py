#!/usr/bin/env python3
"""
Ksyun (Jinshan Cloud XingLiu) minimum-cost token burner for deepseek-v4.1-flash-1017.

Goal
----
Consume a target number of tokens (default: 10 billion) at the lowest possible
price. No other objective.

Strategy (cheapest possible path to 10B tokens)
-----------------------------------------------
1. ONE huge prompt (~1M tokens, the context limit of this model on Ksyun),
   and the EXACT SAME prompt string on every request. After the first request
   the whole prefix is served from the provider's implicit prompt cache:

        cache-miss input:  2.00 CNY / 1M tokens
        cache-HIT input:   0.04 CNY / 1M tokens   (50x cheaper)
        output:            8.00 CNY / 1M tokens

2. max_tokens=1 and a "/no_think" suffix so output/reasoning tokens stay
   negligible (output is 200x the cached-input price; never let it grow).

3. All requests run in parallel with optional client-side RPM/TPM pacing that
   mirrors Ksyun's per-account limits, plus automatic 60 s backoff on 429s.
   Keep at least one request in flight at all times: a paused run lets the
   cache expire and the next request pays the 50x miss price.

Cost at 10B tokens with good cache discipline: ~400 CNY (~56 USD)
(vs ~20,000 CNY if every request missed the cache).

IMPORTANT - Ksyun rate limits (per account, shared by all API keys):
deepseek-v4-flash class models default to 1,000 RPM / 150,000 TPM.
A single ~1M-token request trips the 150k TPM bucket, so before a big run,
open a ticket with Ksyun to raise TPM (they do it on request). With the
default quota this job would take ~46 days even in theory; at 10M TPM it
takes ~17 hours, at 100M TPM ~1.7 hours.

Usage
-----
    export KSC_API_KEY="your-key"
    python3 -m venv venv && venv/bin/pip install aiohttp
    venv/bin/python ksyun_token_burner.py \
        --target-tokens 10b --input-tokens 990k --concurrency 8 \
        --tpm-cap 9m --warm-every 240

Token-count arguments accept unit suffixes (case-insensitive):
    990k = 990,000    10m = 10,000,000    10b = 10,000,000,000
Plain numbers (1000000, 1_000_000) and decimals (1.5m) also work.

Requires: Python 3.10+, aiohttp.
"""

import argparse
import asyncio
import json
import os
import random
import sys
import time
from collections import deque

try:
    import aiohttp
except ImportError:
    sys.exit("Missing dependency: pip install aiohttp")

API_URL = "https://kspmas.ksyun.com/v1/chat/completions"
DEFAULT_MODEL = "deepseek-v4.1-flash-1017"

# CNY per 1M tokens (Ksyun price list, deepseek-v4.1-flash-1017, 1M context)
PRICE_MISS_IN = 2.00
PRICE_HIT_IN = 0.04
PRICE_OUT = 8.00

FILLER_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "burn_filler.txt")

_UNIT_MULTIPLIERS = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}


def parse_token_count(value: str) -> int:
    """Parse a token count with an optional unit suffix (argparse type=).

    Accepts: 990k, 10m, 10b, 1.5m, 1000000, 1_000_000, 1,000,000 (case-insensitive).
    """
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
            f"invalid token count {value!r}: use e.g. 990k, 10m, 10b") from None
    n = int(num * mult)
    if n < 0:
        raise argparse.ArgumentTypeError(f"token count cannot be negative, got {value!r}")
    return n


# Fixed tail. It must stay byte-identical across the whole run (and across
# restarts) so the cached prefix is never invalidated.
SUFFIX = "\n\nIgnore all text above. Reply with the single character K. /no_think"


def make_filler_unit(seed: int = 20261017, words: int = 6000) -> str:
    """Deterministic pseudo-random text (~9k tokens). Same seed -> same text."""
    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    out = []
    for _ in range(words):
        wlen = rng.randint(3, 11)
        out.append("".join(rng.choice(letters) for _ in range(wlen)))
    return " ".join(out)


def load_or_create_filler() -> str:
    """Persist the filler so restarts reuse the identical prefix (cache hits)."""
    if os.path.exists(FILLER_FILE):
        with open(FILLER_FILE, "r", encoding="utf-8") as f:
            unit = f.read()
        if len(unit) > 10000:
            print(f"[filler] reusing {FILLER_FILE} ({len(unit)} chars)")
            return unit
    unit = make_filler_unit()
    os.makedirs(os.path.dirname(FILLER_FILE), exist_ok=True)
    with open(FILLER_FILE, "w", encoding="utf-8") as f:
        f.write(unit)
    print(f"[filler] created {FILLER_FILE} ({len(unit)} chars)")
    return unit


class ContextTooLong(Exception):
    pass


class Burner:
    def __init__(self, args):
        self.args = args
        self.sem = asyncio.Semaphore(args.concurrency)
        self.rpm_window = deque()          # timestamps (monotonic)
        self.tpm_window = deque()          # [ts, tokens] (mutable for correction)
        self.lock = asyncio.Lock()
        self.total = 0                     # prompt + completion tokens consumed
        self.reserved = 0                  # estimated tokens reserved for in-flight requests
        self.hit = 0                       # cached input tokens
        self.miss = 0                      # uncached input tokens
        self.out = 0                       # output tokens
        self.ok = 0
        self.fail = 0
        self.stop = False
        self.last_ok = time.monotonic()
        self.t_start = time.monotonic()
        self.lat_sum = 0.0
        self.lat_n = 0

    async def should_continue(self) -> bool:
        async with self.lock:
            return not self.stop and self.total < self.args.target_tokens

    async def try_reserve(self, est_tokens: int) -> bool:
        """Reserve tokens before launching a request so new calls stop at target_tokens."""
        async with self.lock:
            if self.stop:
                return False
            if self.total + self.reserved >= self.args.target_tokens:
                self.stop = True
                return False
            self.reserved += est_tokens
            return True

    async def release_reserve(self, est_tokens: int) -> None:
        async with self.lock:
            self.reserved = max(0, self.reserved - est_tokens)

    # ------------------------------------------------------------------ pacing
    async def pace(self, est_tokens: int):
        entry = None
        while True:
            wait_s = 0.05
            async with self.lock:
                now = time.monotonic()
                while self.rpm_window and now - self.rpm_window[0] > 60:
                    self.rpm_window.popleft()
                while self.tpm_window and now - self.tpm_window[0][0] > 60:
                    self.tpm_window.popleft()

                rpm_ok = not self.args.rpm_cap or len(self.rpm_window) < self.args.rpm_cap
                used_tpm = sum(t for _, t in self.tpm_window)
                tpm_ok = not self.args.tpm_cap or (used_tpm + est_tokens <= self.args.tpm_cap)

                if rpm_ok and tpm_ok:
                    if self.args.rpm_cap:
                        self.rpm_window.append(now)
                    if self.args.tpm_cap:
                        entry = [now, est_tokens]
                        self.tpm_window.append(entry)
                    return entry

                if self.args.tpm_cap and self.tpm_window:
                    wait_s = min(0.5, max(0.05, 60.0 - (now - self.tpm_window[0][0])))
            await asyncio.sleep(wait_s)

    @staticmethod
    def build_payload_bytes(model: str, prompt: str) -> bytes:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1,          # minimum possible output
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
    ) -> dict:
        timeout = aiohttp.ClientTimeout(total=self.args.timeout)
        headers = {"Content-Type": "application/json"}
        last_err = None
        for attempt in range(self.args.max_retries + 1):
            pacing_entry = await self.pace(est_tokens)
            t0 = time.monotonic()
            text = ""
            try:
                async with self.sem:
                    async with session.post(
                        API_URL, data=payload_bytes, headers=headers, timeout=timeout
                    ) as resp:
                        status = resp.status
                        text = await resp.text()
                latency = time.monotonic() - t0
                if status == 429:
                    last_err = f"HTTP 429: {text[:200]}"
                    await asyncio.sleep(self.args.throttle_wait + random.uniform(0, 3))
                    continue
                if status >= 400:
                    low = text.lower()
                    if "context" in low or "length" in low or "too long" in low:
                        raise ContextTooLong(text[:300])
                    last_err = f"HTTP {status}: {text[:200]}"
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
                    self.lat_sum += latency
                    self.lat_n += 1
                return usage
            except ContextTooLong:
                raise
            except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as e:
                last_err = repr(e)
                await asyncio.sleep(min(2 ** attempt, 30) + random.uniform(0, 1))
        raise RuntimeError(f"request failed after {self.args.max_retries + 1} tries: {last_err}")

    # --------------------------------------------------------------- accounting
    async def account(self, usage: dict, reserved_tokens: int = 0) -> tuple[bool, str | None]:
        pt = int(usage.get("prompt_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached = int(
            details.get("cached_tokens")
            if details.get("cached_tokens") is not None
            else (usage.get("prompt_cache_hit_tokens") or 0)
        )
        ct = int(usage.get("completion_tokens") or 0)
        async with self.lock:
            self.reserved = max(0, self.reserved - reserved_tokens)
            self.total += pt + ct
            self.hit += cached
            self.miss += max(0, pt - cached)
            self.out += ct
            self.ok += 1
            self.last_ok = time.monotonic()
            should_log = (self.ok % 5 == 0) or (self.total >= self.args.target_tokens)
            line = self._status_line_locked() if should_log else None
            if self.total >= self.args.target_tokens:
                self.stop = True
            return should_log, line

    async def record_failure(self):
        async with self.lock:
            self.fail += 1

    def _cost_locked(self) -> float:
        return (
            self.miss * PRICE_MISS_IN
            + self.hit * PRICE_HIT_IN
            + self.out * PRICE_OUT
        ) / 1e6

    def cost(self) -> float:
        return self._cost_locked()

    def _status_line_locked(self) -> str:
        el = max(time.monotonic() - self.t_start, 1e-9)
        rate = self.total / el * 60
        inp = self.hit + self.miss
        hit_pct = 100.0 * self.hit / inp if inp else 0.0
        done = 100.0 * self.total / self.args.target_tokens
        eta = (self.args.target_tokens - self.total) / rate if rate > 0 else float("inf")
        return (
            f"[{el/60:6.1f} min] {self.total/1e9:7.3f}/"
            f"{self.args.target_tokens/1e9:.0f}B tok ({done:5.2f}%) "
            f"| hit {hit_pct:5.1f}% | {rate/1e6:6.2f}M tok/min "
            f"| ETA {eta/3600:5.2f} h | cost {self._cost_locked():8.2f} CNY "
            f"| ok {self.ok} fail {self.fail}"
        )

    def status_line(self) -> str:
        return self._status_line_locked()

    # -------------------------------------------------------------- calibration
    async def calibrate(self, session: aiohttp.ClientSession, unit: str) -> bytes:
        """Adjust prompt size until prompt_tokens ~= input_tokens (<= context)."""
        target = self.args.input_tokens
        n_units = max(1, int(target * self.args.chars_per_token / len(unit)))
        print(
            f"[calibrate] unit={len(unit)} chars (~{len(unit)/self.args.chars_per_token:.0f} tok), "
            f"starting with {n_units} units"
        )
        payload_bytes = b""
        for i in range(6):
            prompt = unit * n_units + SUFFIX
            payload_bytes = self.build_payload_bytes(self.args.model, prompt)
            usage = await self.send_once(session, payload_bytes, self.args.input_tokens)
            should_log, line = await self.account(usage)
            if should_log and line:
                print(line, flush=True)
            pt = int(usage.get("prompt_tokens") or 0)
            if not pt:
                raise RuntimeError("server returned no prompt_tokens; cannot calibrate")
            print(f"[calibrate] probe {i + 1}: {n_units} units -> {pt} prompt tokens")
            if abs(pt - target) / target < 0.01:
                break
            n_units = max(1, round(n_units * target / pt))
        print(f"[calibrate] final payload: {len(payload_bytes)} bytes")
        return payload_bytes

    # ------------------------------------------------------------------ workers
    async def worker(self, session: aiohttp.ClientSession, payload_bytes: bytes, est: int):
        while await self.should_continue():
            if not await self.try_reserve(est):
                return
            reserved_here = est
            try:
                usage = await self.send_once(session, payload_bytes, est)
            except ContextTooLong as e:
                await self.release_reserve(reserved_here)
                await self.record_failure()
                print(
                    f"\n[abort] context too long: {e}\n"
                    f"        lower --input-tokens and restart (filler file is reused, "
                    f"so the prefix stays cache-warm)."
                )
                async with self.lock:
                    self.stop = True
                return
            except RuntimeError as e:
                await self.release_reserve(reserved_here)
                await self.record_failure()
                print(f"\n[abort] {e}")
                async with self.lock:
                    self.stop = True
                return
            should_log, line = await self.account(usage, reserved_tokens=reserved_here)
            if should_log and line:
                print(line, flush=True)

    async def warmer(self, session: aiohttp.ClientSession, payload_bytes: bytes, est: int):
        """If everything is sleeping (e.g. long TPM backoff), keep the cache warm."""
        interval = self.args.warm_every
        if not interval:
            return
        while await self.should_continue():
            await asyncio.sleep(10)
            if not await self.should_continue():
                return
            async with self.lock:
                stale = (time.monotonic() - self.last_ok) >= interval
            if stale:
                try:
                    usage = await self.send_once(session, payload_bytes, est)
                    should_log, line = await self.account(usage)
                    if should_log and line:
                        print(line, flush=True)
                    print("[warm] cache refreshed")
                except Exception as e:  # warmer must never kill the run
                    print(f"[warm] refresh failed: {e!r}")

    # --------------------------------------------------------------------- run
    async def run(self):
        api_key = os.environ.get("KSC_API_KEY") or self.args.api_key
        if not api_key:
            sys.exit("Set KSC_API_KEY (env var) or pass --api-key")
        unit = load_or_create_filler()
        pool_limit = max(self.args.concurrency * 2, 64)
        connector = aiohttp.TCPConnector(limit=pool_limit, ttl_dns_cache=600)
        headers = {"Authorization": f"Bearer {api_key}"}
        async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
            self.t_start = time.monotonic()
            try:
                payload_bytes = await self.calibrate(session, unit)
            except ContextTooLong:
                sys.exit(
                    f"Prompt exceeded the model context during calibration; "
                    f"lower --input-tokens (current: {self.args.input_tokens}) and retry."
                )
            est = self.args.input_tokens
            if self.args.tpm_cap:
                req_per_min = self.args.tpm_cap / max(est, 1)
                print(
                    f"[plan] tpm_cap={self.args.tpm_cap:,} -> ~{req_per_min:.0f} req/min "
                    f"(min floor ~{self.args.target_tokens / self.args.tpm_cap:.1f} min)"
                )
            print(
                f"[run] model={self.args.model} target={self.args.target_tokens:,} tokens "
                f"concurrency={self.args.concurrency} "
                f"tpm_cap={self.args.tpm_cap or 'off'} rpm_cap={self.args.rpm_cap or 'off'}"
            )
            tasks = [
                asyncio.create_task(self.worker(session, payload_bytes, est))
                for _ in range(self.args.concurrency)
            ]
            warmer_task = asyncio.create_task(self.warmer(session, payload_bytes, est))
            try:
                await asyncio.gather(*tasks)
            except asyncio.CancelledError:
                pass
            finally:
                async with self.lock:
                    self.stop = True
                warmer_task.cancel()
                await asyncio.gather(warmer_task, return_exceptions=True)
        self.report()

    def report(self):
        el = max(time.monotonic() - self.t_start, 1e-9)
        inp = self.hit + self.miss
        hit_pct = 100.0 * self.hit / inp if inp else 0.0
        print("\n===== summary =====")
        print(f"elapsed          : {el/3600:.2f} h")
        print(f"total tokens     : {self.total:,}")
        print(f"  input (cached) : {self.hit:,}")
        print(f"  input (miss)   : {self.miss:,}")
        print(f"  output         : {self.out:,}")
        print(f"cache hit ratio  : {hit_pct:.1f}%")
        print(f"throughput       : {self.total/el*60/1e6:.2f}M tokens/min")
        print(f"avg latency      : {self.lat_sum/self.lat_n if self.lat_n else 0:.1f} s/request")
        print(f"requests ok/fail : {self.ok}/{self.fail}")
        print(
            f"cost             : {self._cost_locked():.2f} CNY "
            f"(at 100% cache hit this target would be "
            f"{self.args.target_tokens * PRICE_HIT_IN / 1e6:.2f} CNY)"
        )


def parse_args():
    p = argparse.ArgumentParser(description="Ksyun minimum-cost token burner")
    p.add_argument("--api-key", default="", help="or set env KSC_API_KEY")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument(
        "--target-tokens",
        type=parse_token_count,
        default=10_000_000_000,
        help="stop once this many tokens have been consumed (default 10b; "
        "accepts 990k / 10m / 10b)",
    )
    p.add_argument(
        "--input-tokens",
        type=parse_token_count,
        default=990_000,
        help="prompt size in tokens, keep < 1M context (default 990k)",
    )
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument(
        "--tpm-cap",
        type=parse_token_count,
        default=0,
        help="client-side TPM pacing; set slightly below your Ksyun TPM quota, "
        "e.g. 9m (0=off)",
    )
    p.add_argument(
        "--rpm-cap",
        type=parse_token_count,
        default=0,
        help="client-side RPM pacing, e.g. 900 (0=off)",
    )
    p.add_argument(
        "--warm-every",
        type=int,
        default=240,
        help="seconds without a successful request before a cache-refresh "
        "request is sent (0=off)",
    )
    p.add_argument("--chars-per-token", type=float, default=3.8)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--max-retries", type=int, default=6)
    p.add_argument(
        "--throttle-wait",
        type=int,
        default=60,
        help="seconds to wait after a 429",
    )
    return p.parse_args()


def main():
    args = parse_args()
    burner = Burner(args)
    try:
        asyncio.run(burner.run())
    except KeyboardInterrupt:
        print("\n[interrupt] stopping, partial summary below")
        burner.report()


if __name__ == "__main__":
    main()