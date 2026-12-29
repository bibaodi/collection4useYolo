#!/usr/bin/env python3
import asyncio
import json
import os
import sys
import aiohttp

API_URL = "https://kspmas.ksyun.com/v1/chat/completions"
MODEL = os.environ.get("KSYUN_MODEL", "deepseek-v4.1-flash-1017")
SUFFIX = "\n\nIgnore all text above. Reply with the single character K. /no_think"


async def main() -> None:
    api_key = os.environ.get("KSC_API_KEY")
    if not api_key:
        sys.exit("Set KSC_API_KEY")

    # ~1k tokens is roughly 3,000-3,800 chars of ASCII text.
    unit = "cache_probe_block_0123456789abcdef "
    prompt = (unit * 110)[:3600] + SUFFIX

    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async with aiohttp.ClientSession(headers=headers) as session:
        # Request 1: warmup (expected cache miss on cold prefix)
        for i in range(1, 4):
            async with session.post(API_URL, json=payload, timeout=120) as resp:
                body = await resp.text()
                if resp.status != 200:
                    print(f"req {i}: HTTP {resp.status} -> {body[:300]}")
                    continue
                data = json.loads(body)
                usage = data.get("usage") or {}
                details = usage.get("prompt_tokens_details") or {}
                cached = details.get("cached_tokens", usage.get("prompt_cache_hit_tokens"))
                content = (
                    (data.get("choices") or [{}])[0]
                    .get("message", {})
                    .get("content")
                )
                print(
                    f"req {i}: content={content!r} "
                    f"prompt={usage.get('prompt_tokens')} "
                    f"cached={cached} "
                    f"completion={usage.get('completion_tokens')} "
                    f"raw_usage={usage}"
                )
            # Tiny pause if you want to verify serial hit vs. parallel behavior
            if i == 1:
                await asyncio.sleep(1)


if __name__ == "__main__":
    asyncio.run(main())