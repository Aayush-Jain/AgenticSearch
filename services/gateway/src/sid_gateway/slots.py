"""FIFO leases on llama-server slots, shared by single-session jobs and team agents.

A slot runs one agent at a time. Waiters are served strictly in arrival order (one ticket each),
so a team agent queued behind worker jobs waits its turn and vice versa. Leases can be taken from
the event loop (``acquire_async``) or from agent threads (``acquire``).
"""

from __future__ import annotations

import asyncio
import itertools
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from .telemetry import TELEMETRY


class SlotPool:
    def __init__(self, n: int) -> None:
        self.size = n
        self._cond = threading.Condition()
        self._free = list(range(n))
        self._tickets: deque[int] = deque()
        self._next = itertools.count()
        self.busy: dict[int, str | None] = {i: None for i in range(n)}
        self._waits: dict[int, dict[str, Any]] = {}  # ticket -> telemetry of the wait
        self._leases: dict[int, dict[str, Any]] = {}  # slot -> telemetry of the lease

    def _enqueue(self, owner: str) -> int:
        ticket = next(self._next)
        self._waits[ticket] = {
            "owner": owner,
            "enqueued": time.time(),
            "waiters_ahead": len(self._tickets),
            "busy_at_enqueue": self.size - len(self._free),
        }
        self._tickets.append(ticket)
        return ticket

    def _take(self, ticket: int, owner: str) -> int | None:
        if self._free and self._tickets and self._tickets[0] == ticket:
            self._tickets.popleft()
            slot = self._free.pop(0)
            self.busy[slot] = owner
            self._leases[slot] = self._waits.pop(ticket, {"owner": owner, "enqueued": time.time()}) | {
                "granted": time.time()
            }
            self._cond.notify_all()
            return slot
        return None

    def _abandon(self, ticket: int) -> None:
        try:
            self._tickets.remove(ticket)
        except ValueError:
            pass
        wait = self._waits.pop(ticket, None)
        if wait is not None:
            TELEMETRY.emit(
                "slot_leases",
                {**wait, "abandoned": True, "wait_ms": (time.time() - wait["enqueued"]) * 1000, "pool_size": self.size},
            )
        self._cond.notify_all()

    def acquire(self, owner: str, should_stop: Callable[[], object] = lambda: None, poll_s: float = 0.2) -> int | None:
        """Blocks until a slot is free and this caller is first in line; None if ``should_stop()``
        turns truthy while waiting."""
        with self._cond:
            ticket = self._enqueue(owner)
            while True:
                slot = self._take(ticket, owner)
                if slot is not None:
                    return slot
                if should_stop():
                    self._abandon(ticket)
                    return None
                self._cond.wait(poll_s)

    async def acquire_async(
        self, owner: str, should_stop: Callable[[], object] = lambda: None, poll_s: float = 0.02
    ) -> int | None:
        with self._cond:
            ticket = self._enqueue(owner)
            slot = self._take(ticket, owner)
        try:
            while slot is None:
                await asyncio.sleep(poll_s)
                with self._cond:
                    slot = self._take(ticket, owner)
                    if slot is None and should_stop():
                        self._abandon(ticket)
                        return None
            return slot
        except asyncio.CancelledError:
            with self._cond:
                if slot is not None:
                    self._release_locked(slot)
                else:
                    self._abandon(ticket)
            raise

    def release(self, slot: int) -> None:
        with self._cond:
            self._release_locked(slot)

    def _release_locked(self, slot: int) -> None:
        if self.busy.get(slot) is None and slot in self._free:
            raise RuntimeError(f"slot {slot} released twice")
        self.busy[slot] = None
        self._free.append(slot)
        self._free.sort()
        lease = self._leases.pop(slot, None)
        if lease is not None:
            now = time.time()
            TELEMETRY.emit(
                "slot_leases",
                {
                    **lease,
                    "slot": slot,
                    "wait_ms": (lease["granted"] - lease["enqueued"]) * 1000,
                    "held_ms": (now - lease["granted"]) * 1000,
                    "waiters_at_release": len(self._tickets),
                    "pool_size": self.size,
                },
            )
        self._cond.notify_all()

    def has_waiters(self) -> bool:
        with self._cond:
            return bool(self._tickets)

    def snapshot(self) -> dict[str, object]:
        with self._cond:
            return {"slots": dict(self.busy), "waiting": len(self._tickets)}
