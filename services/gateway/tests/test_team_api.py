"""The /v1/teams HTTP API and the team side of /v1/info and /v1/slots."""

from __future__ import annotations

import time

from conftest import CORPUS, doc_for, turn
from fastapi.testclient import TestClient
from team_fakes import ChatScripts, FakeCorpus, Scripts, finalize, search, team_task
from test_jobs import BlockingRunner, _task

from sid_contracts import TeamJob
from sid_gateway.app import create_app
from sid_gateway.team import TeamStore

T_SEARCH = {"model_alias": "t-tech/T-Search"}
SEARCHSWARM = {"model_alias": "SearchSwarm/SearchSwarm-30B-A3B"}


def _app(settings, scripts: Scripts, llm: dict | None = None):  # type: ignore[no-untyped-def]
    runner = BlockingRunner()
    runner.release.set()
    factories = {"llm_factory": scripts.factory, "chat_factory": ChatScripts({}).factory, "corpus_factory": lambda cid: FakeCorpus()}
    return create_app(settings, runner=runner, corpora={CORPUS.corpus_id: CORPUS}, team_factories=factories, llm_summary=llm)


def test_team_http_api(settings):
    scripts = Scripts({"w0": [turn(search("q1")), turn(finalize(doc_for("q1", 0)))], "w1": [turn(search("q2")), turn(finalize(doc_for("q2", 0)))]})
    with TestClient(_app(settings, scripts)) as client:
        task = team_task(collab={"enabled": True, "share_on": ["finalize"]})
        body = task.model_dump(mode="json")
        r = client.post("/v1/teams", json=body)
        assert r.status_code == 202, r.text
        rid = r.json()["request_id"]
        assert rid == task.request_id
        done = client.get(f"/v1/teams/{rid}", params={"wait_s": 10}).json()
        assert done["status"] == "done" and done["result"]["status"] == "ok"
        assert [a["agent_id"] for a in done["result"]["agents"]] == ["w0", "w1"]
        assert client.post("/v1/teams", json=body).status_code == 200
        assert client.post("/v1/teams", json={**body, "question": "other"}).status_code == 409

        log = client.get(f"/v1/teams/{rid}/log").json()
        assert log[0]["kind"] == "team_start" and log[-1]["kind"] == "team_done"
        tail = client.get(f"/v1/teams/{rid}/log", params={"after": log[-2]["seq"]}).json()
        assert [e["seq"] for e in tail] == [log[-1]["seq"]]
        assert client.get("/v1/teams/run-x/team/a1").status_code == 404
        assert client.get("/v1/teams/run-x/team/a1/log").status_code == 404
        assert client.delete(f"/v1/teams/{rid}").json()["status"] == "done"

        bad = client.post("/v1/teams", json={**body, "run_id": "r2", "agent_profile": "nope"})
        assert bad.status_code == 422
        generic = team_task(profile="searchswarm-sid", collab={"enabled": True, "delivery": "round_start"}, run_id="r3")
        assert client.post("/v1/teams", json=generic.model_dump(mode="json")).status_code == 422
        missing = client.post("/v1/teams", json={**body, "run_id": "r4", "corpus_id": "missing"})
        assert missing.status_code == 503

        info = client.get("/v1/info").json()
        assert {"tsearch-team", "searchswarm-native", "searchswarm-sid", "qwen4b-generic"} <= set(info["agent_profiles"])
        assert "inbox.md" in info["team_prompts_sha256"] and info["team_relay"] is False
        assert info["agent_profiles"]["searchswarm-native"]["tool_format"] == "hermes"
        slots = client.get("/v1/slots").json()
        assert slots["slots"] == {"0": None, "1": None} and slots["teams"] == []


def test_profiles_run_only_on_their_own_model(settings):
    with TestClient(_app(settings, Scripts({}), llm=SEARCHSWARM)) as client:
        r = client.post("/v1/teams", json=team_task().model_dump(mode="json"))
        assert r.status_code == 503 and "expects 't-tech/T-Search'" in r.text and r.headers["Retry-After"] == "30"
        own_endpoint = team_task(agents=("w0",), profile="qwen4b-generic", run_id="q")
        assert client.post("/v1/teams", json=own_endpoint.model_dump(mode="json")).status_code == 202
        single = client.post("/v1/retrievals", json=_task(0).model_dump(mode="json"))
        assert single.status_code == 503 and "SearchSwarm" in single.text


def test_unfinished_team_waits_for_its_model(settings):
    task = team_task()
    now = time.time()
    TeamStore(settings.state_dir / "teams.sqlite").put_job(TeamJob(request_id=task.request_id, status="running", task=task, submitted_at=now, started_at=now))
    with TestClient(_app(settings, Scripts({}), llm=SEARCHSWARM)) as client:
        r = client.get(f"/v1/teams/{task.request_id}")
        assert r.status_code == 503 and "expects 't-tech/T-Search'" in r.text
        assert client.post("/v1/teams", json=task.model_dump(mode="json")).status_code == 503
    scripts = Scripts({"w0": [turn(finalize())], "w1": [turn(finalize())]})
    with TestClient(_app(settings, scripts, llm=T_SEARCH)) as client:
        done = client.get(f"/v1/teams/{task.request_id}", params={"wait_s": 10}).json()
        assert done["status"] == "done" and done["result"]["status"] == "ok" and done["result"]["restarts"] == 1


def test_single_slot_needs_relay(settings):
    one = settings.model_copy(update={"slots": 1})
    body = team_task().model_dump(mode="json")
    with TestClient(_app(one, Scripts({}))) as client:
        r = client.post("/v1/teams", json=body)
        assert r.status_code == 422 and "SID_GATEWAY_TEAM_RELAY" in r.text
        single = team_task(agents=("w0",), run_id="solo").model_dump(mode="json")
        assert client.post("/v1/teams", json=single).status_code == 202
    relay = one.model_copy(update={"team_relay": True, "state_dir": one.state_dir.parent / "relay"})
    scripts = Scripts({"w0": [turn(finalize())], "w1": [turn(finalize())]})
    with TestClient(_app(relay, scripts)) as client:
        assert client.post("/v1/teams", json=body).status_code == 202
        assert client.get("/v1/info").json()["team_relay"] is True
        done = client.get(f"/v1/teams/{team_task().request_id}", params={"wait_s": 10}).json()
        assert done["status"] == "done"
