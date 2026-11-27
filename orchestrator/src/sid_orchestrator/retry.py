"""Bounded retries for calls to local services: outages wait, request errors return to the caller."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

import httpx

log = logging.getLogger("sid_orchestrator.retry")

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


class SearchUnavailable(RuntimeError):
    """search-svc stayed unreachable; the run fails as infrastructure, never with degraded results."""


async def request_with_retry(
    call: Callable[[], Awaitable[httpx.Response]],
    service: str,
    unavailable: type[Exception],
    max_unavailable_s: float,
    initial_delay_s: float = 5.0,
    max_delay_s: float = 60.0,
) -> httpx.Response:
    """Retries transport errors, 429 and 5xx with exponential backoff and returns any other response.

    Raises ``unavailable`` once the service has been unreachable for ``max_unavailable_s``, so an
    outage surfaces as an infrastructure failure instead of degrading the run.
    """
    waited, delay = 0.0, initial_delay_s
    while True:
        try:
            r = await call()
            if r.status_code not in RETRY_STATUS:
                return r
            err = f"{r.status_code}: {r.text[:200]}"
        except httpx.TransportError as exc:
            err = repr(exc)
        if waited >= max_unavailable_s:
            raise unavailable(f"{service} unavailable for {waited:.0f}s: {err}")
        log.warning("%s unavailable (%s); retrying in %.0fs", service, err, delay)
        await asyncio.sleep(delay)
        waited += delay
        delay = min(delay * 2, max_delay_s)
