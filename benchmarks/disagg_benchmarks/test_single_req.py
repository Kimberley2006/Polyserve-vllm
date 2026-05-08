#!/usr/bin/env python3
"""Quick test: send one non-streaming request through the proxy and print response."""
import aiohttp
import asyncio
import json
import sys

async def main():
    url = "http://localhost:10001/v1/chat/completions"
    body = {
        "model": "/root/share/models/Qwen3-30B-A3B",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 5,
        "stream": False,
    }
    print(f"Sending non-streaming request to {url}...", flush=True)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=700)) as session:
        async with session.post(url, json=body) as resp:
            print(f"Status: {resp.status}", flush=True)
            print(f"Headers: {dict(resp.headers)}", flush=True)
            raw = await resp.read()
            print(f"Body length: {len(raw)} bytes", flush=True)
            print(f"Body (first 2000 chars): {raw[:2000]}", flush=True)
            try:
                j = json.loads(raw)
                print(f"\nParsed keys: {list(j.keys())}", flush=True)
                choices = j.get("choices", [])
                print(f"Choices: {choices}", flush=True)
                usage = j.get("usage", {})
                print(f"Usage: {usage}", flush=True)
            except json.JSONDecodeError as e:
                print(f"JSON parse error: {e}", flush=True)

asyncio.run(main())
