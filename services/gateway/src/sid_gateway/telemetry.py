"""Local telemetry for sizing context windows, slots, output budgets and memory.

Append-only JSONL under ``runs/telemetry/``, one file per stream and day (``<stream>-YYYY-MM-DD.jsonl``):

- ``gateway``: one record per gateway start: settings, what llama-server reports, serving env.
- ``llm_calls``: one record per chat request sent through the gateway: owner tags, endpoint, slot,
  requested ``max_tokens``, message count, server timings (prefill/decode/cache/draft), usage,
  finish reason, and how many requests to that endpoint were in flight at start and at peak.
- ``slot_leases``: one record per slot lease (or abandoned wait): FIFO wait, hold time, queue depth.
- ``agents``: one record per finished session or team agent: status, termination, peak context, usage.
- ``samples``: periodic snapshots of every llama-server's ``/slots`` and ``/metrics``, process and
  system memory, and the gateway's slot pool and queues.

``sid-eval telemetry`` summarizes the files. Telemetry is off until ``configure()``; writes never
raise into the caller.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger(__name__)


class _Flight:
    __slots__ = ("start", "peak")

    def __init__(self, n: int) -> None:
        self.start = n
        self.peak = n


class Telemetry:
    def __init__(self) -> None:
        self.directory: Path | None = None
        self._lock = threading.Lock()
        self._active: dict[str, set[_Flight]] = {}
        self._warned = False

    def configure(self, directory: Path | None) -> None:
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory

    def emit(self, stream: str, record: dict[str, Any]) -> None:
        directory = self.directory
        if directory is None:
            return
        line = json.dumps({"ts": time.time(), **record}, ensure_ascii=False, default=str) + "\n"
        try:
            with self._lock, open(directory / f"{stream}-{time.strftime('%Y-%m-%d')}.jsonl", "a") as f:
                f.write(line)
        except OSError:
            if not self._warned:
                self._warned = True
                log.exception("telemetry write to %s failed; further failures are silent", directory)

    def begin(self, endpoint: str) -> _Flight:
        """Counts a request to ``endpoint`` as in flight; every in-flight request tracks its peak."""
        with self._lock:
            active = self._active.setdefault(endpoint, set())
            flight = _Flight(len(active) + 1)
            active.add(flight)
            for other in active:
                other.peak = max(other.peak, len(active))
            return flight

    def end(self, endpoint: str, flight: _Flight) -> None:
        with self._lock:
            self._active.get(endpoint, set()).discard(flight)


TELEMETRY = Telemetry()


def peak_context(http_calls: list[dict[str, Any]]) -> int | None:
    """Largest prompt + completion of any call in a ledger: the context the agent actually needed."""
    peaks = [
        int(u.get("prompt_tokens") or 0) + int(u.get("completion_tokens") or 0)
        for u in (c.get("usage") or {} for c in http_calls)
    ]
    return max(peaks) if peaks else None


# -- samplers


def parse_prometheus(text: str) -> dict[str, float]:
    """``llamacpp:name{labels} value`` lines -> ``{"name{labels}": value}``."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, value = line.rpartition(" ")
        try:
            out[name.removeprefix("llamacpp:")] = float(value)
        except ValueError:
            continue
    return out


_PORT = re.compile(r"--port\s+(\d+)")
_ALIAS = re.compile(r"--alias\s+(\S+)")
_WATCHED = ("llama-server", "sid-search", "sid-gateway")


def parse_ps(text: str, own_pid: int) -> list[dict[str, Any]]:
    """``ps -axo pid=,rss=,command=`` -> resident memory of the stack's processes."""
    procs = []
    for line in text.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        pid, rss_kb, command = int(parts[0]), int(parts[1]), parts[2]
        name = next((w for w in _WATCHED if w in command), "gateway" if pid == own_pid else None)
        if name is None:
            continue
        port, alias = _PORT.search(command), _ALIAS.search(command)
        procs.append(
            {
                "pid": pid,
                "name": name,
                "port": int(port.group(1)) if port else None,
                "alias": alias.group(1) if alias else None,
                "rss_bytes": rss_kb * 1024,
            }
        )
    return procs


def parse_vm_stat(text: str) -> dict[str, int]:
    """macOS ``vm_stat`` -> bytes per page category."""
    size = re.search(r"page size of (\d+) bytes", text)
    page = int(size.group(1)) if size else 16384
    out: dict[str, int] = {}
    for line in text.splitlines()[1:]:
        key, _, value = line.partition(":")
        value = value.strip().rstrip(".")
        if value.isdigit():
            out[re.sub(r"\W+", "_", key.strip().lower().removeprefix("pages ")).strip("_")] = int(value) * page
    return out


def parse_swap(text: str) -> dict[str, float]:
    """``sysctl -n vm.swapusage`` (``total = 2048.00M  used = 1068.25M ...``) -> bytes."""
    units = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    return {k: float(v) * units[u] for k, v, u in re.findall(r"(\w+) = ([\d.]+)([KMG])", text)}


async def _run(*cmd: str) -> str:
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
    )
    out, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
    return out.decode(errors="replace")


async def system_memory() -> dict[str, Any]:
    if sys.platform != "darwin":
        return {}
    vm, swap, total, level = await asyncio.gather(
        _run("vm_stat"),
        _run("sysctl", "-n", "vm.swapusage"),
        _run("sysctl", "-n", "hw.memsize"),
        _run("sysctl", "-n", "kern.memorystatus_level"),
    )
    return {
        "total_bytes": int(total.strip() or 0),
        "pages": parse_vm_stat(vm),
        "swap": parse_swap(swap),
        "free_level_pct": int(level.strip()) if level.strip().isdigit() else None,
    }


class Sampler:
    """Every ``every_s`` seconds: each llama-server's slots and metrics, memory, gateway gauges."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        servers: dict[str, str],
        gauges: Callable[[], dict[str, Any]],
        every_s: float,
    ) -> None:
        self._client = client
        self._servers = servers  # name -> server root (no /v1)
        self._gauges = gauges
        self._every = every_s

    async def _server(self, root: str) -> dict[str, Any]:
        out: dict[str, Any] = {"root": root}
        try:
            slots = (await self._client.get(f"{root}/slots", timeout=3)).json()
            out["slots"] = [
                {
                    k: s.get(k)
                    for k in (
                        "id", "n_ctx", "is_processing", "id_task",
                        "n_prompt_tokens", "n_prompt_tokens_processed", "n_prompt_tokens_cache",
                    )
                }
                | {"n_decoded": ((s.get("next_token") or [{}])[0] or {}).get("n_decoded")}
                for s in slots
            ]  # fmt: skip
            out["metrics"] = parse_prometheus((await self._client.get(f"{root}/metrics", timeout=3)).text)
        except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
            out["error"] = repr(exc)
        return out

    async def sample(self) -> dict[str, Any]:
        names = list(self._servers)
        servers = await asyncio.gather(*(self._server(self._servers[n]) for n in names))
        record: dict[str, Any] = {"servers": dict(zip(names, servers, strict=True)), "gateway": self._gauges()}
        try:
            record["processes"] = parse_ps(await _run("ps", "-axo", "pid=,rss=,command="), os.getpid())
            record["memory"] = await system_memory()
        except (OSError, TimeoutError, ValueError) as exc:
            record["memory_error"] = repr(exc)
        return record

    async def run(self) -> None:
        while True:
            try:
                TELEMETRY.emit("samples", await self.sample())
            except Exception:  # noqa: BLE001 - sampling must never take the gateway down
                log.exception("telemetry sample failed")
            await asyncio.sleep(self._every)
