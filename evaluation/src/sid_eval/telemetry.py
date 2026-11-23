"""Summary of the gateway's local telemetry (``runs/telemetry/*.jsonl``) for sizing decisions.

    sid-eval telemetry [--since 2026-11-21] [--dir runs/telemetry] [--out FILE]

- Context: per model and agent profile, the context each agent needed (its largest prompt +
  completion) against the slot's ``n_ctx``, how often calls ran close to it, and how agents ended.
- Output budget: completion tokens against ``max_tokens`` and the share of calls it cut off.
- Speed by concurrency: prefill/decode rates and prefill time (time to first token; calls are not
  streamed) by the number of requests in flight, plus server-side aggregate rates by busy slots.
- Slots: how many were busy, how often requests queued, lease waits and hold times.
- Memory: resident memory per process, system free level, swap, wired and compressed memory.
"""

from __future__ import annotations

import bisect
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .metrics import percentile
from .runner import RUNS

DEFAULT_DIR = RUNS / "telemetry"
STREAMS = ("gateway", "llm_calls", "slot_leases", "agents", "samples")
GB = 1 << 30


def load(directory: Path = DEFAULT_DIR, since: str | None = None) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in STREAMS}
    for stream in STREAMS:
        for path in sorted(directory.glob(f"{stream}-*.jsonl")):
            if since and path.stem.removeprefix(f"{stream}-") < since:
                continue
            with path.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        out[stream].append(json.loads(line))
                    except ValueError:
                        continue  # a torn last line from a killed process
    return out


def _n(x: float | None, digits: int = 0) -> str:
    return "–" if x is None else f"{x:,.{digits}f}"


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def _q(values: list[float], *qs: float) -> list[float | None]:
    return [percentile(values, q) for q in qs]


def _table(header: list[str], rows: Iterable[list[str]]) -> list[str]:
    rows = list(rows)
    if not rows:
        return ["(no data)", ""]
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(r) + " |" for r in rows), ""]


def _endpoint(url: str) -> str:
    u = urlsplit(url)
    return f"{u.hostname}:{u.port}"


def _total(call: dict[str, Any]) -> int:
    u = call.get("usage") or {}
    return int(u.get("prompt_tokens") or 0) + int(u.get("completion_tokens") or 0)


class _SlotContext:
    """``n_ctx`` per endpoint over time, from samples and gateway starts."""

    def __init__(self, samples: list[dict[str, Any]], gateway: list[dict[str, Any]]) -> None:
        points: dict[str, list[tuple[float, int]]] = defaultdict(list)
        for s in samples:
            for endpoint, server in (s.get("servers") or {}).items():
                slots = server.get("slots") or []
                if slots and slots[0].get("n_ctx"):
                    points[endpoint].append((s["ts"], int(slots[0]["n_ctx"])))
        for g in gateway:
            n_ctx = (g.get("llm") or {}).get("n_ctx_per_slot")
            if g.get("event") == "start" and n_ctx:
                points[_endpoint(g["settings"]["llm_base_url"])].append((g["ts"], int(n_ctx)))
        self._series: dict[str, tuple[list[float], list[int]]] = {}
        for endpoint, p in points.items():
            p.sort()
            self._series[endpoint] = ([t for t, _ in p], [n for _, n in p])

    def at(self, endpoint: str | None, ts: float) -> int | None:
        series = self._series.get(endpoint or "")
        if not series:
            return None
        times, values = series
        return values[max(bisect.bisect_right(times, ts) - 1, 0)]


def _context(calls: list[dict[str, Any]], agents: list[dict[str, Any]], ctx: _SlotContext) -> list[str]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for c in calls:
        if c.get("usage"):
            groups[(c.get("model") or "?", c.get("profile") or "?")].append(c)
    rows = []
    for (model, profile), cs in sorted(groups.items()):
        peaks: dict[str, int] = defaultdict(int)
        utils: list[float] = []
        windows: Counter[int] = Counter()
        for c in cs:
            total = _total(c)
            key = f"{c.get('owner')}#{c.get('attempt', '')}"
            peaks[key] = max(peaks[key], total)
            n_ctx = ctx.at(c.get("endpoint"), c.get("t_start") or c["ts"])
            if n_ctx:
                windows[n_ctx] += 1
                utils.append(total / n_ctx)
        n_ctx = windows.most_common(1)[0][0] if windows else None
        p50, p90, p99, top = _q(list(peaks.values()), 50, 90, 99, 100)
        over = [sum(u > t for u in utils) / len(utils) if utils else None for t in (0.5, 0.75, 0.9)]
        fit = math.ceil(p99 * 1.1 / 4096) * 4096 if p99 else None
        rows.append(
            [model, profile, str(len(cs)), str(len(peaks)), _n(n_ctx), _n(p50), _n(p90), _n(p99), _n(top),
             _pct(top / n_ctx if top and n_ctx else None), *map(_pct, over), _n(fit)]
        )  # fmt: skip
    ends: dict[str, Counter[str]] = defaultdict(Counter)
    for a in agents:
        ends[a.get("profile") or "?"][a.get("termination") or a.get("status") or "?"] += 1
    return [
        "## Context",
        "",
        "Peak = an agent's largest prompt + completion. Fit = p99 peak + 10%, rounded up to 4096: a slot "
        "context that would have held 99% of agents.",
        "",
        *_table(
            ["Model", "Profile", "Calls", "Agents", "n_ctx", "Peak p50", "p90", "p99", "max", "max/n_ctx",
             ">50%", ">75%", ">90%", "Fit"],
            rows,
        ),  # fmt: skip
        *_table(
            ["Profile", "Agents", "How agents ended"],
            ([p, str(sum(c.values())), ", ".join(f"{k} {v}" for k, v in c.most_common(6))] for p, c in sorted(ends.items())),
        ),
    ]


def _budget(calls: list[dict[str, Any]]) -> list[str]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for c in calls:
        if c.get("usage"):
            groups[(c.get("model") or "?", c.get("profile") or "?")].append(c)
    rows = []
    for (model, profile), cs in sorted(groups.items()):
        completion = [int(c["usage"].get("completion_tokens") or 0) for c in cs]
        reasoning = [int(c.get("reasoning_chars") or 0) for c in cs]
        budgets = Counter(c.get("max_tokens") for c in cs if c.get("max_tokens"))
        cut = sum(c.get("finish_reason") == "length" for c in cs) / len(cs)
        rows.append(
            [model, profile, *map(_n, _q(completion, 50, 95, 100)), _n(budgets.most_common(1)[0][0] if budgets else None),
             _pct(cut), *map(_n, _q(reasoning, 50, 95))]
        )  # fmt: skip
    return [
        "## Output budget",
        "",
        *_table(
            ["Model", "Profile", "Completion p50", "p95", "max", "max_tokens", "Cut by max_tokens",
             "Reasoning chars p50", "p95"],
            rows,
        ),  # fmt: skip
    ]


def _speed(calls: list[dict[str, Any]]) -> list[str]:
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for c in calls:
        if c.get("timings"):
            groups[(c.get("endpoint") or "?", c.get("model") or "?", int(c.get("inflight_peak") or 1))].append(c["timings"])
    rows = []
    for (endpoint, model, level), ts in sorted(groups.items()):
        prefill = [t["prompt_n"] / t["prompt_ms"] * 1000 for t in ts if t.get("prompt_ms") and t.get("prompt_n")]
        decode = [t["predicted_n"] / t["predicted_ms"] * 1000 for t in ts if t.get("predicted_ms") and t.get("predicted_n")]
        prompt_s = [t["prompt_ms"] / 1000 for t in ts if t.get("prompt_ms") is not None]
        new = [float(t.get("prompt_n") or 0) for t in ts]
        cached = sum(int(t.get("cache_n") or 0) for t in ts)
        processed = sum(int(t.get("prompt_n") or 0) for t in ts)
        drafted = sum(int(t.get("draft_n") or 0) for t in ts)
        accepted = sum(int(t.get("draft_n_accepted") or 0) for t in ts)
        rows.append(
            [endpoint, model, str(level), str(len(ts)), _n(percentile(prefill, 50)), _n(percentile(decode, 50), 1),
             *(_n(x, 1) for x in _q(prompt_s, 50, 95)), *map(_n, _q(new, 50, 95)),
             _pct(cached / (cached + processed) if cached + processed else None),
             _pct(accepted / drafted if drafted else None)]
        )  # fmt: skip
    return [
        "## Speed by concurrency (per call)",
        "",
        "In flight = the most requests to that server at once during the call. Prefill s is the time to the "
        "first token. New tokens = prompt tokens not served from the slot's cache.",
        "",
        *_table(
            ["Server", "Model", "In flight", "Calls", "Prefill tok/s p50", "Decode tok/s p50", "Prefill s p50",
             "p95", "New tokens p50", "p95", "Cached", "Draft accepted"],
            rows,
        ),  # fmt: skip
    ]


def _aggregate(samples: list[dict[str, Any]]) -> list[str]:
    """Server-side progress between consecutive samples, from each slot's decoded/processed counters."""
    prev: dict[str, tuple[float, dict[int, dict[str, Any]]]] = {}
    acc: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    spans: dict[str, float] = defaultdict(float)
    for s in sorted(samples, key=lambda s: s["ts"]):
        for endpoint, server in (s.get("servers") or {}).items():
            slots = {x["id"]: x for x in server.get("slots") or [] if x.get("id") is not None}
            p = prev.get(endpoint)
            prev[endpoint] = (s["ts"], slots)
            if p is None or not slots:
                continue
            dt = s["ts"] - p[0]
            if dt <= 0 or dt > 60:
                continue
            decoded = prompt = 0
            for sid, now in slots.items():
                before = p[1].get(sid) or {}
                same = before.get("id_task") == now.get("id_task")
                decoded += max((now.get("n_decoded") or 0) - (before.get("n_decoded") or 0 if same else 0), 0)
                prompt += max(
                    (now.get("n_prompt_tokens_processed") or 0)
                    - (before.get("n_prompt_tokens_processed") or 0 if same else 0),
                    0,
                )
            busy = max(sum(bool(x.get("is_processing")) for x in slots.values()),
                       sum(bool(x.get("is_processing")) for x in p[1].values()))  # fmt: skip
            a = acc[(endpoint, busy)]
            a[0], a[1], a[2] = a[0] + dt, a[1] + decoded, a[2] + prompt
            spans[endpoint] += dt
    rows = [
        [endpoint, str(busy), _pct(dt / spans[endpoint]), _n(dec / dt, 1), _n(pre / dt)]
        for (endpoint, busy), (dt, dec, pre) in sorted(acc.items())
        if dt > 0
    ]
    return [
        "## Aggregate throughput by busy slots (server side)",
        "",
        "From slot progress between samples: tokens of calls that start and end between two samples are "
        "missed, so trust this for long generations (T-Search, SearchSwarm) and the per-call table for short ones.",
        "",
        *_table(["Server", "Busy slots", "Share of time", "Decode tok/s", "Prefill tok/s"], rows),
    ]


def _slots(samples: list[dict[str, Any]], leases: list[dict[str, Any]]) -> list[str]:
    gauges = [s["gateway"] for s in samples if s.get("gateway")]
    busy = Counter(int(g.get("slots_busy") or 0) for g in gauges)
    queued = sum(bool(g.get("slot_waiters")) for g in gauges) / len(gauges) if gauges else None
    pools = Counter(r.get("pool_size") for r in leases if r.get("pool_size"))
    granted = [r for r in leases if not r.get("abandoned")]
    waits = [float(r.get("wait_ms") or 0) / 1000 for r in granted]
    holds = [float(r.get("held_ms") or 0) / 1000 for r in granted]
    lines = [
        "## Slots",
        "",
        f"Gateway samples: {len(gauges)}; time with a request queued for a slot: {_pct(queued)}; "
        f"pool size(s): {dict(pools) or '–'}.",
        "",
        *_table(["Busy slots", "Share of time"], ([str(k), _pct(v / len(gauges))] for k, v in sorted(busy.items()))),
        *_table(
            ["Leases", "Waited > 1 s", "Wait s p50", "p95", "max", "Held s p50", "p95", "max", "Abandoned waits"],
            [
                [str(len(granted)), _pct(sum(w > 1 for w in waits) / len(waits) if waits else None),
                 *(_n(x, 1) for x in _q(waits, 50, 95, 100)), *(_n(x) for x in _q(holds, 50, 95, 100)),
                 str(len(leases) - len(granted))]
            ] if leases else [],
        ),  # fmt: skip
    ]
    return lines


def _memory(samples: list[dict[str, Any]]) -> list[str]:
    rss: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for s in samples:
        for p in s.get("processes") or []:
            rss[(p.get("name") or "?", str(p.get("port") or ""), p.get("alias") or "")].append(p["rss_bytes"] / GB)
    mem = [s["memory"] for s in samples if s.get("memory")]
    level = [float(m["free_level_pct"]) for m in mem if m.get("free_level_pct") is not None]
    swap = [m.get("swap", {}).get("used", 0) / GB for m in mem]
    wired = [m.get("pages", {}).get("wired_down", 0) / GB for m in mem]
    compressed = [m.get("pages", {}).get("occupied_by_compressor", 0) / GB for m in mem]
    total = mem[-1].get("total_bytes", 0) / GB if mem else None
    return [
        "## Memory",
        "",
        *_table(
            ["Process", "Port", "Model", "RSS GB p50", "max"],
            ([n, port, alias, *(_n(x, 1) for x in _q(v, 50, 100))] for (n, port, alias), v in sorted(rss.items())),
        ),
        *_table(
            ["Total GB", "Free level min", "p50", "Swap used GB max", "Wired GB max", "Compressed GB max"],
            [[_n(total), _n(min(level)) + "%", _n(percentile(level, 50)) + "%", _n(max(swap), 1), _n(max(wired), 1),
              _n(max(compressed), 1)]] if level else [],
        ),  # fmt: skip
    ]


def _quality(agents: list[dict[str, Any]], runs: Path) -> list[str]:
    """Joins agents (``run_id`` = experiment/variant/query) with the run's per-query scores."""
    queries: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for a in agents:
        parts = str(a.get("run_id") or "").split("/")
        if len(parts) < 3:
            continue
        q = queries[(parts[0], parts[1])].setdefault(parts[2], {"peak": 0, "limit": False, "cut": False})
        q["peak"] = max(q["peak"], a.get("peak_context_tokens") or 0)
        q["limit"] |= "context" in str(a.get("termination") or "")
        q["cut"] |= "length" in (a.get("finish_reasons") or [])
    rows = []
    for (exp, variant), qs in sorted(queries.items()):
        path = runs / exp / variant / "per_query.jsonl"
        if not path.exists():
            continue
        scored = {r["query_id"]: r for r in map(json.loads, path.read_text().splitlines()) if r.get("present")}
        both = {q: s for q, s in qs.items() if q in scored}
        if not both:
            continue
        hit = [float(scored[q].get("recall@10") or 0) for q, s in both.items() if s["limit"]]
        rest = [float(scored[q].get("recall@10") or 0) for q, s in both.items() if not s["limit"]]
        wall = [float(scored[q].get("elapsed_ms") or 0) / 1000 for q in both]
        rows.append(
            [f"{exp}:{variant}", str(len(both)), _pct(len(hit) / len(both)), _n(sum(hit) / len(hit) if hit else None, 3),
             _n(sum(rest) / len(rest) if rest else None, 3), _pct(sum(s["cut"] for s in both.values()) / len(both)),
             _n(percentile([s["peak"] for s in both.values()], 50)), _n(percentile(wall, 50))]
        )  # fmt: skip
    return [
        "## Quality by context pressure",
        "",
        "Per query: did any agent end on its context limit, or have a call cut by max_tokens; Recall@10 from the run.",
        "",
        *_table(
            ["Run", "Queries", "Hit context limit", "R@10 when hit", "R@10 otherwise", "Output cut",
             "Peak context p50", "Wall s p50"],
            rows,
        ),  # fmt: skip
    ]


def _only(data: dict[str, list[dict[str, Any]]], experiment: str) -> dict[str, list[dict[str, Any]]]:
    """Records of one experiment, and the samples taken while it ran."""
    prefix = f"{experiment}/"
    mine = {
        "llm_calls": [r for r in data["llm_calls"] if str(r.get("run_id") or "").startswith(prefix)],
        "agents": [r for r in data["agents"] if str(r.get("run_id") or "").startswith(prefix)],
        "slot_leases": [r for r in data["slot_leases"] if str(r.get("owner") or "").startswith(prefix)],
    }
    stamps = [r["ts"] for rs in mine.values() for r in rs]
    lo, hi = (min(stamps), max(stamps)) if stamps else (0.0, -1.0)
    return {**data, **mine, "samples": [s for s in data["samples"] if lo <= s["ts"] <= hi]}


def build_telemetry_report(
    directory: Path = DEFAULT_DIR, since: str | None = None, experiment: str | None = None, runs: Path = RUNS
) -> str:
    data = load(directory, since)
    if experiment:
        data = _only(data, experiment)
    if not any(data[s] for s in STREAMS if s != "gateway"):
        return f"No telemetry under {directory}" + (f" for {experiment}" if experiment else "") + "."
    calls, samples = data["llm_calls"], data["samples"]
    stamps = [r["ts"] for stream in data.values() for r in stream if "ts" in r]
    starts = [g for g in data["gateway"] if g.get("event") == "start"]
    head = [
        f"# Telemetry: {directory}" + (f" (since {since})" if since else "") + (f", {experiment}" if experiment else ""),
        "",
        f"{len(calls)} model calls, {len(data['agents'])} finished agents, {len(data['slot_leases'])} slot leases, "
        f"{len(samples)} samples, {len(starts)} gateway starts, over {(max(stamps) - min(stamps)) / 3600:.1f} h.",
        "",
    ]
    if starts:
        env = starts[-1].get("serving_env") or {}
        keys = ("SERVE_MODEL", "TSEARCH_SLOTS", "TSEARCH_CTX_PER_SLOT", "TSEARCH_KV_TYPE", "TSEARCH_MTP", "COORD_SLOTS",
                "COORD_CTX_PER_SLOT", "SID_GATEWAY_TEAM_RELAY")  # fmt: skip
        head += ["Latest serving config: " + ", ".join(f"{k}={env[k]}" for k in keys if k in env), ""]
    ctx = _SlotContext(samples, data["gateway"])
    return "\n".join(
        head
        + _context(calls, data["agents"], ctx)
        + _quality(data["agents"], runs)
        + _budget(calls)
        + _speed(calls)
        + _aggregate(samples)
        + _slots(samples, data["slot_leases"])
        + _memory(samples)
    )
