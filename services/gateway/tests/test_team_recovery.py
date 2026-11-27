"""Spawn admission under concurrency, and team recovery after SIGKILL at seven store boundaries."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from conftest import doc_for
from team_fakes import FakeCorpus, make_deps, team_task
from team_scenario import round_task, scenario, scenario_task

from sid.id_stream import IdStream
from sid_gateway.team import TeamManager, TeamStore
from sid_gateway.team.admission import Admission, SpawnRequest, audit
from sid_gateway.team.bus import AgentRecord, TeamBus

TESTS = Path(__file__).parent


def _stress_once(seed: int, store: TeamStore) -> None:
    rng = random.Random(seed)
    roots = rng.randint(1, 2)
    cfg = {"enabled": True, "max_agents": rng.randint(roots, 6), "max_depth": rng.randint(1, 3), "max_children": rng.randint(1, 3)}
    task = team_task(agents=tuple(f"r{i}" for i in range(roots)), spawn=cfg, run_id=f"stress-{seed}")
    bus = TeamBus(task, store)
    admission = Admission(bus, task.spawn)
    for i, spec in enumerate(task.agents):
        bus.add_agent(AgentRecord(agent_id=spec.name, ordinal=i, query=spec.query, label=spec.name))
    threads: list[threading.Thread] = []
    lock = threading.Lock()

    def start_of(req: SpawnRequest, child_id: str):  # type: ignore[no-untyped-def]
        return f"q {req.task}", {"context": "fresh"}

    def worker(rec: AgentRecord, wrng: random.Random) -> None:
        for _ in range(wrng.randint(1, 4)):
            time.sleep(wrng.random() * 0.0005)
            reqs = [SpawnRequest(label=f"h{wrng.randint(0, 3)}", task=f"angle {wrng.getrandbits(40):x}") for _ in range(wrng.randint(1, 3))]
            for a in admission.admit(rec, reqs, start_of):
                if a.agent is not None and not a.existing:
                    t = threading.Thread(target=worker, args=(a.agent, random.Random(wrng.random())))
                    with lock:
                        threads.append(t)
                    t.start()

    for rec in list(bus.agents.values()):
        t = threading.Thread(target=worker, args=(rec, random.Random(rng.random())))
        threads.append(t)
        t.start()
    while True:
        with lock:
            pending = [t for t in threads if t.is_alive()]
        if not pending:
            break
        for t in pending:
            t.join()
    agents = [a.view() for a in bus.agents.values()]
    assert audit(agents, task.spawn) == [], (seed, cfg)
    persisted = {r["agent_id"] for r in store.agents(task.request_id)}
    assert persisted == set(bus.agents), seed
    for parent in bus.agents.values():
        kids = sorted(int(a.agent_id.rsplit(".", 1)[1]) for a in bus.agents.values() if a.parent == parent.agent_id)
        assert kids == list(range(1, len(kids) + 1)), (seed, parent.agent_id, kids)
    labels = [a.label.lower() for a in bus.agents.values()]
    assert len(labels) == len(set(labels)), seed
    spawns = [e for e in store.events(task.request_id) if e.kind == "spawn"]
    assert len(spawns) == len(bus.agents) - roots, seed


def test_spawn_admission_holds_caps_under_200_interleavings(tmp_path):
    store = TeamStore(tmp_path / "stress.sqlite")
    for seed in range(200):
        _stress_once(seed, store)


def test_reissued_spawn_maps_onto_the_existing_child(tmp_path):
    store = TeamStore(tmp_path / "t.sqlite")
    task = team_task(agents=("root",), spawn={"enabled": True})
    bus = TeamBus(task, store)
    root = bus.add_agent(AgentRecord(agent_id="root", ordinal=0, query="q", label="root"))
    first = Admission(bus, task.spawn).admit(root, [SpawnRequest("a", "look at alpha")], lambda r, c: ("q", {}))
    assert first[0].agent is not None and first[0].agent.agent_id == "root.1"

    again = TeamBus(task, store)
    again.load()
    restarted = again.agents["root"]
    out = Admission(again, task.spawn).admit(restarted, [SpawnRequest("other", "a different task")], lambda r, c: ("q", {}))
    assert out[0].existing and out[0].agent.agent_id == "root.1" and len(again.agents) == 2


def _crash(base: Path, boundary: str) -> None:
    child = subprocess.run(
        [sys.executable, str(TESTS / "team_crash_child.py"), str(base), boundary],
        cwd=TESTS,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert child.returncode == -9, child.stdout + child.stderr[-3000:]


def _resume(base: Path, boundary: str):  # type: ignore[no-untyped-def]
    store = TeamStore(base / "teams.sqlite")
    task, models = scenario(boundary, store)
    deps = make_deps(base, store=store, corpus=FakeCorpus(), **models)
    manager = TeamManager(deps, max_teams=2)

    async def go():  # type: ignore[no-untyped-def]
        resumed = await manager.start()
        job = await manager.get(task.request_id, wait_s=60)
        await manager.stop()
        return resumed, job

    resumed, job = asyncio.run(go())
    started = set(models["chats"].chats if "chats" in models else models["scripts"].llms)
    return store, resumed, job, started


def _check_mailbox(result, pre_messages: set[str]) -> None:  # type: ignore[no-untyped-def]
    kinds = [e.kind for e in result.events]
    assert [e.seq for e in result.events] == list(range(len(result.events)))
    assert "team_resumed" in kinds and kinds.count("team_start") == 1
    ids = [m.msg_id for m in result.messages]
    assert len(ids) == len(set(ids)) and pre_messages <= set(ids)
    by_id = {m.msg_id: m for m in result.messages}
    for d in result.deliveries:
        assert d.recipient in by_id[d.msg_id].recipients
    keys = [(d.msg_id, d.recipient, d.recipient_attempt) for d in result.deliveries]
    assert len(keys) == len(set(keys))


def _expected_ids(team: str, n: int) -> list[str]:
    stream = IdStream(seed=int(hashlib.sha256(team.encode()).hexdigest()[:12], 16))
    return [next(stream) for _ in range(n)]


@pytest.mark.parametrize("boundary", ["spawn", "model_response", "docmap", "message", "delivery", "agent_done"])
def test_team_recovers_after_sigkill(tmp_path, boundary):
    _crash(tmp_path, boundary)
    before = TeamStore(tmp_path / "teams.sqlite")
    team = scenario_task().request_id
    assert before.get_job(team).status == "running"
    pre_messages = {m.msg_id for m in before.messages(team)}
    pre_docmap = before.docmap(team)
    pre_rows = {r["agent_id"]: r for r in before.agents(team)}

    store, resumed, job, started = _resume(tmp_path, boundary)
    assert resumed == [team]
    assert job is not None and job.status == "done" and job.restarts == 1
    result = job.result
    assert result.status == "ok" and result.restarts == 1, result
    assert [a.agent_id for a in result.agents] == ["root", "root.1"]
    assert all(a.state == "done" and a.result.status == "ok" and a.result.ranked for a in result.agents)
    assert audit(result.agents, scenario_task().spawn) == []
    assert not started & {a for a, r in pre_rows.items() if r["state"] == "done"}  # finished agents never re-run
    rows = {r["agent_id"]: r for r in store.agents(team)}
    for agent, row in pre_rows.items():
        assert rows[agent]["calls_total"] >= row["calls_total"]  # budgets count calls from before the crash
    if boundary == "model_response":
        assert pre_rows["root.1"]["calls_total"] == 1 and rows["root.1"]["calls_total"] > 1

    kinds = [e.kind for e in result.events]
    assert kinds.count("spawn") <= 1 and kinds.count("spawn") + kinds.count("spawn_reissued") >= 1
    _check_mailbox(result, pre_messages)

    docmap = store.docmap(team)
    assert docmap[: len(pre_docmap)] == pre_docmap and len(docmap) == len(set(docmap))
    expected = dict(zip(docmap, _expected_ids(team, len(docmap)), strict=True))
    shown: dict[str, str] = {}
    for path in (tmp_path / "traces").rglob("*.json.gz"):
        trace = json.loads(gzip.decompress(path.read_bytes()))
        for m in trace["extra"].get("messages", []):
            if m["role"] == "tool":
                for mfid, data_id in re.findall(r'<doc id="(\d{6})[^"]*" doc_length=\d+ title="Title of ([^"]+)">', m["content"]):
                    shown[data_id] = mfid
    assert shown and all(expected[d] == mf for d, mf in shown.items())


def test_tsearch_team_recovers_after_sigkill_at_a_round_transition(tmp_path):
    _crash(tmp_path, "round")
    before = TeamStore(tmp_path / "teams.sqlite")
    team = round_task().request_id
    saved = [m for m in before.messages(team) if m.body.startswith("saved after round")]
    assert len(saved) == 1 and saved[0].sender == "w1" and saved[0].recipients == ["w0"]
    pre_rows = {r["agent_id"]: r for r in before.agents(team)}
    assert pre_rows["w1"]["state"] == "running"

    store, resumed, job, started = _resume(tmp_path, "round")
    assert resumed == [team] and job is not None and job.status == "done"
    result = job.result
    assert result.status == "ok" and result.restarts == 1
    agents = {a.agent_id: a for a in result.agents}
    assert all(a.state == "done" and a.result.status == "ok" for a in agents.values())
    assert agents["w1"].attempt == 2 and [r.chunk_id for r in agents["w1"].result.ranked] == [doc_for("q1", 0)]
    assert not started & {a for a, r in pre_rows.items() if r["state"] == "done"}
    _check_mailbox(result, {saved[0].msg_id})
    resaved = [m for m in result.messages if m.body.startswith("saved after round") and m.sender_attempt == 2]
    assert len(resaved) <= 1  # the re-run round shares again only if w0 is still running
