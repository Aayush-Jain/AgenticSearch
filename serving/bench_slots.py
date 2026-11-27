"""S0 serving measurements for the T-Search llama-server.

For each (slots, MTP) configuration: restart llama-server, run 1..slots concurrent sessions with
distinct ~6K-token prompts pinned to their own slots, and record prefill/decode speed and memory.
On the operating configuration, also run the isolation test: the same temperature-0 request alone
and alongside another session must produce identical output.

    uv run --project services/gateway python serving/bench_slots.py --slots 1,2,3 --mtp on,off
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
URL = "http://127.0.0.1:8000"


def corpus_text(n_chars: int, offset: int) -> str:
    out, total = [], 0
    with (ROOT / "data/scifact/collection/docs.jsonl").open() as f:
        for i, line in enumerate(f):
            if i < offset:
                continue
            text = json.loads(line)["contents"]
            out.append(text)
            total += len(text)
            if total >= n_chars:
                break
    return "\n\n".join(out)


def request(slot: int, text: str, max_tokens: int, cache: bool = False) -> dict[str, Any]:
    return {
        "model": "t-tech/T-Search",
        "messages": [
            {"role": "system", "content": "You are a careful scientific reader."},
            {"role": "user", "content": f"{text}\n\nList the five most important findings above, one line each."},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "id_slot": slot,
        "cache_prompt": cache,
    }


def footprint(pid: int) -> dict[str, float]:
    out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    rss = int(subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout or 0)
    m = re.search(r"phys_footprint:\s+([\d.]+)\s+(MB|GB)", out)
    phys = float(m.group(1)) / (1024 if m and m.group(2) == "MB" else 1) if m else float("nan")
    return {"rss_gb": rss / 1048576, "phys_footprint_gb": phys}


def free_memory_pct() -> int:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    m = re.search(r"free percentage: (\d+)%", out)
    return int(m.group(1)) if m else -1


async def wait_ready(client: httpx.AsyncClient, timeout_s: float = 600) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            if (await client.get(f"{URL}/health")).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(2)
    raise TimeoutError("llama-server not ready")


async def chat(client: httpx.AsyncClient, body: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = await client.post(f"{URL}/v1/chat/completions", json=body)
    r.raise_for_status()
    data = r.json()
    msg = data["choices"][0]["message"]
    return {
        "wall_s": time.perf_counter() - t0,
        "timings": data.get("timings", {}),
        "text": (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or ""),
    }


async def throughput(client: httpx.AsyncClient, slots: int, prompts: list[str], max_tokens: int) -> list[dict]:
    rows = []
    for n in range(1, slots + 1):
        t0 = time.perf_counter()
        outs = await asyncio.gather(*(chat(client, request(i, prompts[i], max_tokens)) for i in range(n)))
        wall = time.perf_counter() - t0
        t = [o["timings"] for o in outs]
        rows.append(
            {
                "concurrent": n,
                "wall_s": round(wall, 1),
                "prompt_tokens_each": t[0].get("prompt_n"),
                "prefill_tok_s_each": [round(x.get("prompt_per_second", 0)) for x in t],
                "decode_tok_s_each": [round(x.get("predicted_per_second", 0), 1) for x in t],
                "decode_tok_s_total": round(sum(x.get("predicted_per_second", 0) for x in t), 1),
                "completion_tokens_total": sum(x.get("predicted_n", 0) for x in t),
                "end_to_end_tok_s": round(sum(x.get("predicted_n", 0) for x in t) / wall, 1),
                "draft_accept": [
                    round(x["draft_n_accepted"] / x["draft_n"], 2) if x.get("draft_n") else None for x in t
                ],
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    return rows


async def isolation(client: httpx.AsyncClient, probe: str, other: str) -> dict[str, Any]:
    body = request(0, probe, 384)
    alone_1 = await chat(client, body)
    alone_2 = await chat(client, body)
    together, _ = await asyncio.gather(chat(client, body), chat(client, request(1, other, 768)))
    return {
        "alone_repeat_identical": alone_1["text"] == alone_2["text"],
        "alone_vs_concurrent_identical": alone_1["text"] == together["text"],
        "chars": len(alone_1["text"]),
        "first_divergence": next(
            (i for i, (a, b) in enumerate(zip(alone_1["text"], together["text"])) if a != b),
            None if alone_1["text"] == together["text"] else min(len(alone_1["text"]), len(together["text"])),
        ),
    }


async def run_config(slots: int, mtp: str, prompts: list[str], max_tokens: int, do_isolation: bool) -> dict:
    env = os.environ | {"TSEARCH_SLOTS": str(slots), "TSEARCH_MTP": mtp}
    log = (ROOT / f"logs/bench-tsearch-s{slots}-mtp{mtp}.log").open("w")
    proc = subprocess.Popen([str(ROOT / "serving/start_tsearch.sh")], env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        async with httpx.AsyncClient(timeout=1800) as client:
            await wait_ready(client)
            await chat(client, request(0, "warm up", 8))
            result: dict[str, Any] = {"slots": slots, "mtp": mtp}
            result["throughput"] = await throughput(client, slots, prompts, max_tokens)
            result["memory"] = footprint(proc.pid) | {"system_free_pct": free_memory_pct()}
            if do_isolation and slots >= 2:
                result["isolation"] = await isolation(client, prompts[0][:12000], prompts[1])
                print(json.dumps(result["isolation"]), flush=True)
            return result
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=60)
        log.close()


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", default="1,2,3")
    ap.add_argument("--mtp", default="on,off")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", default=str(ROOT / "serving/bench_slots.json"))
    args = ap.parse_args()
    prompts = [corpus_text(24000, 400 * i) for i in range(3)]
    results = []
    for mtp in args.mtp.split(","):
        for slots in [int(s) for s in args.slots.split(",")]:
            print(f"== slots={slots} mtp={mtp}", flush=True)
            results.append(await run_config(slots, mtp, prompts, args.max_tokens, do_isolation=True))
            Path(args.out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
