"""Local telemetry: per-call records, slot leases, agent ends, samplers and the gateway start record."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from conftest import doc_for, turn
from fastapi.testclient import TestClient
from team_fakes import Scripts, finalize, search, team_task
from test_team_api import _app
from test_transport import COMPLETION

from sid_gateway.instrumentation import CallLedger, RecordingTransport
from sid_gateway.slots import SlotPool
from sid_gateway.telemetry import (
    TELEMETRY,
    Sampler,
    parse_prometheus,
    parse_ps,
    parse_swap,
    parse_vm_stat,
)


def _read(directory: Path, stream: str) -> list[dict]:
    return [json.loads(line) for f in sorted(directory.glob(f"{stream}-*.jsonl")) for line in f.read_text().splitlines()]


@pytest.fixture
def telemetry(tmp_path: Path) -> Iterator[Path]:
    directory = tmp_path / "telemetry"
    TELEMETRY.configure(directory)
    yield directory
    TELEMETRY.configure(None)


def test_each_chat_request_is_recorded_with_its_owner_budget_and_timings(telemetry):
    ledger = CallLedger(tags={"source": "team", "owner": "t1/w0", "profile": "tsearch-team"})
    client = httpx.Client(
        transport=RecordingTransport(httpx.MockTransport(lambda r: httpx.Response(200, json=COMPLETION)), 2, ledger)
    )
    body = {"model": "t-tech/T-Search", "messages": [{"role": "user", "content": "q"}], "max_tokens": 4096}
    client.post("http://127.0.0.1:8000/v1/chat/completions", json=body)

    (call,) = _read(telemetry, "llm_calls")
    assert call["owner"] == "t1/w0" and call["profile"] == "tsearch-team" and call["endpoint"] == "127.0.0.1:8000"
    assert call["slot_id"] == 2 and call["max_tokens"] == 4096 and call["n_messages"] == 1
    assert call["usage"]["prompt_tokens"] == 120 and call["timings"]["cache_n"] == 100
    assert call["finish_reason"] == "tool_calls" and call["n_tool_calls"] == 1
    assert call["inflight_start"] == call["inflight_peak"] == 1 and call["status"] == 200


def test_in_flight_requests_see_each_other(telemetry):
    first = TELEMETRY.begin("h:1")
    second = TELEMETRY.begin("h:1")
    other = TELEMETRY.begin("h:2")
    TELEMETRY.end("h:1", second)
    assert (first.start, first.peak, second.start, other.peak) == (1, 2, 2, 1)
    TELEMETRY.end("h:1", first)
    assert TELEMETRY.begin("h:1").start == 1


def test_off_until_configured(tmp_path):
    TELEMETRY.emit("llm_calls", {"x": 1})
    assert not list(tmp_path.rglob("*.jsonl"))


def test_slot_leases_record_waits_holds_and_abandoned_waits(telemetry):
    pool = SlotPool(1)
    slot = pool.acquire("a")
    got: list[int | None] = []
    waiter = threading.Thread(target=lambda: got.append(pool.acquire("b")))
    waiter.start()
    while not pool.has_waiters():
        pass
    stop = threading.Event()
    quitter = threading.Thread(target=lambda: got.append(pool.acquire("c", should_stop=stop.is_set, poll_s=0.01)))
    quitter.start()
    stop.set()
    quitter.join()
    pool.release(slot)
    waiter.join()
    pool.release(got[-1])  # type: ignore[arg-type]

    leases = _read(telemetry, "slot_leases")
    by_owner = {r["owner"]: r for r in leases}
    assert by_owner["a"]["wait_ms"] >= 0 and by_owner["a"]["held_ms"] > 0 and by_owner["a"]["busy_at_enqueue"] == 0
    assert by_owner["b"]["busy_at_enqueue"] == 1 and by_owner["b"]["waiters_ahead"] == 0 and by_owner["b"]["slot"] == 0
    assert by_owner["c"]["abandoned"] is True and by_owner["c"]["waiters_ahead"] == 1
    assert all(r["pool_size"] == 1 for r in leases)


def test_parsers():
    metrics = parse_prometheus(
        "# HELP x\nllamacpp:prompt_tokens_total 256945\nllamacpp:requests_processing 2\n"
        'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 14062\n'
    )
    assert metrics == {
        "prompt_tokens_total": 256945.0,
        "requests_processing": 2.0,
        'spec_decode_num_accepted_tokens_per_pos_total{position="0"}': 14062.0,
    }
    procs = parse_ps(
        "  51878 38295008 tools/llama.cpp/llama-server --model m.gguf --alias t-tech/T-Search --port 8000\n"
        "  4242 1000 /usr/bin/python other\n  777 2048 python -m uvicorn\n",
        own_pid=777,
    )
    assert procs == [
        {"pid": 51878, "name": "llama-server", "port": 8000, "alias": "t-tech/T-Search", "rss_bytes": 38295008 * 1024},
        {"pid": 777, "name": "gateway", "port": None, "alias": None, "rss_bytes": 2048 * 1024},
    ]
    vm = parse_vm_stat(
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:     13511.\n"
        "Pages wired down:    2221589.\nPages occupied by compressor:    10.\n"
    )
    assert vm == {"free": 13511 * 16384, "wired_down": 2221589 * 16384, "occupied_by_compressor": 10 * 16384}
    assert parse_swap("total = 2048.00M  used = 1068.25M  free = 979.75M  (encrypted)")["used"] == 1068.25 * (1 << 20)


def test_sampler_reads_slots_metrics_and_gauges():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slots":
            slot = {"id": 0, "n_ctx": 65536, "is_processing": True, "n_prompt_tokens": 33289, "next_token": [{"n_decoded": 7}]}
            return httpx.Response(200, json=[slot])
        return httpx.Response(200, text="llamacpp:requests_processing 1\n")

    async def go() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            sampler = Sampler(client, {"127.0.0.1:8000": "http://127.0.0.1:8000"}, lambda: {"slots_busy": 1}, 5.0)
            return await sampler.sample()

    record = asyncio.run(go())
    server = record["servers"]["127.0.0.1:8000"]
    assert server["slots"][0]["n_ctx"] == 65536 and server["slots"][0]["n_decoded"] == 7
    assert server["metrics"] == {"requests_processing": 1.0} and record["gateway"] == {"slots_busy": 1}


def test_gateway_records_its_start_and_every_finished_agent(settings):
    scripts = Scripts({"w0": [turn(search("q1")), turn(finalize(doc_for("q1", 0)))], "w1": [turn(finalize(doc_for("q2", 0)))]})
    with TestClient(_app(settings, scripts)) as client:
        rid = client.post("/v1/teams", json=team_task().model_dump(mode="json")).json()["request_id"]
        assert client.get(f"/v1/teams/{rid}", params={"wait_s": 10}).json()["status"] == "done"
    directory = settings.state_dir.parent / "telemetry"
    start, stop = _read(directory, "gateway")
    assert start["event"] == "start" and start["settings"]["slots"] == 2 and "tsearch-team" in start["agent_profiles"]
    assert stop["event"] == "stop"
    agents = {r["agent"]: r for r in _read(directory, "agents")}
    assert set(agents) == {"w0", "w1"} and agents["w0"]["source"] == "team" and agents["w0"]["status"] == "ok"
    assert agents["w0"]["owner"].endswith("/w0") and agents["w0"]["slots"] and agents["w0"]["turns"] == 2
    assert {r["owner"].split("/")[-1] for r in _read(directory, "slot_leases")} == {"w0", "w1"}
