from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Response

from retriever_agent import HttpSearchClient

from sid_contracts import SCHEMA_VERSION, CorpusInfo, RetrievalJob, TeamEvent, TeamJob, TeamTask, WorkerTask

from .jobs import IdempotencyConflict, JobManager, QueueFull
from .profiles import Profile, harness_identity, load_profiles
from .session import SessionRunner
from .settings import GatewaySettings
from .slots import SlotPool
from .store import JobStore
from .team import TeamDeps, TeamManager, TeamStore, load_agent_profiles, team_prompts_sha256
from .team.corpus import HttpCorpus
from .team.loops.generic import default_chat_factory
from .telemetry import TELEMETRY, Sampler

log = logging.getLogger("sid_gateway")
SERVING_ENV = ("TSEARCH_", "COORD_", "SERVE_MODEL", "SID_GATEWAY_", "LLAMA_")


async def _llm_props(client: httpx.AsyncClient, base_url: str, wait_s: float) -> dict[str, Any]:
    root = base_url.removesuffix("/v1")
    deadline = asyncio.get_running_loop().time() + wait_s
    while True:
        try:
            if (await client.get(f"{root}/health")).status_code == 200:
                props = (await client.get(f"{root}/props")).json()
                return props
        except httpx.HTTPError:
            pass
        if asyncio.get_running_loop().time() > deadline:
            raise RuntimeError(f"llama-server at {root} not ready after {wait_s}s")
        await asyncio.sleep(2)


async def _openai_summary(client: httpx.AsyncClient, base_url: str, wait_s: float) -> dict[str, Any]:
    """``llm_backend=openai`` (vLLM): ``/health`` and the served model ids; no slots to verify."""
    root = base_url.rstrip("/").removesuffix("/v1")
    deadline = asyncio.get_running_loop().time() + wait_s
    while True:
        try:
            if (await client.get(f"{root}/health")).status_code == 200:
                models = (await client.get(f"{base_url.rstrip('/')}/models")).json()
                ids = sorted(m.get("id", "") for m in models.get("data", []))
                return {"backend": "openai", "base_url": base_url, "models": ids, "total_slots": None}
        except (httpx.HTTPError, ValueError):
            pass
        if asyncio.get_running_loop().time() > deadline:
            raise RuntimeError(f"OpenAI-compatible server at {base_url} not ready after {wait_s}s")
        await asyncio.sleep(2)


def _props_summary(props: dict[str, Any]) -> dict[str, Any]:
    template = props.get("chat_template") or ""
    gen = props.get("default_generation_settings") or {}
    return {
        "build_info": props.get("build_info"),
        "model_path": props.get("model_path"),
        "model_alias": props.get("model_alias"),
        "total_slots": props.get("total_slots"),
        "n_ctx_per_slot": gen.get("n_ctx"),
        "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest() if template else None,
    }


def served_model(lock: dict[str, Any] | None, llm: dict[str, Any]) -> dict[str, Any] | None:
    """The ``models.lock`` artifact llama-server is serving (matched on the model file name)."""
    path = llm.get("model_path")
    if not lock or not path:
        return None
    name = Path(path).name
    for artifact in lock.get("artifacts", []):
        if Path(artifact.get("path") or artifact.get("file") or "").name == name:
            return {k: artifact.get(k) for k in ("role", "repo", "revision", "file", "sha256")}
    return {"file": name, "sha256": None}


def model_mismatch(served: str | None, expected: str | None) -> str | None:
    """A profile bound to the gateway's llama-server runs only when its own model is loaded there."""
    if served and expected and served != expected:
        return f"llama-server serves {served!r} but the profile expects {expected!r}; swap models with `make serve-model`"
    return None


def _no_llm(*_: Any) -> Any:
    raise RuntimeError("no T-Search LLM client configured for team agents")


class CorpusCatalog:
    """Caches search-svc corpus descriptors; sessions read the cache from worker threads."""

    def __init__(self, client: httpx.AsyncClient, base_url: str) -> None:
        self._client = client
        self._base = base_url
        self.cache: dict[str, CorpusInfo] = {}

    async def ensure(self, corpus_id: str) -> CorpusInfo:
        if corpus_id not in self.cache:
            r = await self._client.get(f"{self._base}/corpora/{corpus_id}/info")
            if r.status_code == 404:
                raise KeyError(corpus_id)
            r.raise_for_status()
            self.cache[corpus_id] = CorpusInfo.model_validate(r.json())
        return self.cache[corpus_id]


def create_app(
    settings: GatewaySettings | None = None,
    runner: Any | None = None,
    corpora: dict[str, CorpusInfo] | None = None,
    team_factories: dict[str, Any] | None = None,
    llm_summary: dict[str, Any] | None = None,
) -> FastAPI:
    """``runner``, ``corpora``, ``team_factories`` (llm_factory, chat_factory, corpus_factory) and
    ``llm_summary`` (what llama-server reports) replace the model server and search-svc in tests."""
    settings = settings or GatewaySettings()
    profiles: dict[str, Profile] = load_profiles(settings.profiles_dir)
    agent_profiles = load_agent_profiles(settings.agents_dir, settings.prompts_dir)
    for name, ap in agent_profiles.items():
        if ap.loop == "tsearch" and ap.harness_profile not in profiles:
            raise RuntimeError(f"agent profile {name} needs harness profile {ap.harness_profile!r}")
    relay = settings.team_relay and settings.slots == 1
    if settings.team_relay and not relay:
        log.warning("SID_GATEWAY_TEAM_RELAY ignored: relay mode is for a single slot (slots=%d)", settings.slots)
    state: dict[str, Any] = {}

    def team_model(name: str) -> str | None:
        ap = agent_profiles.get(name)
        return ap.endpoint.model if ap is not None and ap.endpoint.base_url is None else None

    def refuse_wrong_model(expected: str | None) -> None:
        reason = model_mismatch(state["llm"].get("model_alias"), expected)
        if reason:
            raise HTTPException(503, reason, headers={"Retry-After": "30"})

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
        TELEMETRY.configure(settings.telemetry_dir or settings.state_dir.parent / "telemetry")
        client = httpx.AsyncClient(timeout=30.0)
        catalog = CorpusCatalog(client, settings.search_base_url)
        catalog.cache.update(corpora or {})
        llm_pool = httpx.HTTPTransport(limits=httpx.Limits(max_connections=settings.slots * 2 + 4))
        if runner is None and settings.llm_backend == "openai":
            summary = await _openai_summary(client, settings.llm_base_url, wait_s=settings.llm_wait_s)
            session_runner = SessionRunner(settings, profiles, catalog.cache, llm_pool=llm_pool)
        elif runner is None:
            props = await _llm_props(client, settings.llm_base_url, wait_s=settings.llm_wait_s)
            summary = _props_summary(props)
            if settings.verify_slots and summary["total_slots"] != settings.slots:
                raise RuntimeError(
                    f"llama-server has {summary['total_slots']} slots but gateway is configured for "
                    f"{settings.slots}; slot leases would not isolate sessions"
                )
            session_runner = SessionRunner(settings, profiles, catalog.cache, llm_pool=llm_pool)
        else:
            summary = llm_summary or {"fake_runner": True}
            session_runner = runner
        store = JobStore(settings.state_dir / "jobs.sqlite")
        interrupted = store.fail_interrupted()
        if interrupted:
            log.warning("closed %d jobs interrupted by a previous gateway process", interrupted)
        slot_pool = SlotPool(settings.slots)
        manager = JobManager(session_runner, store, slot_pool, settings.max_queue)
        await manager.start()

        factories = dict(team_factories or {})
        if "llm_factory" not in factories and isinstance(session_runner, SessionRunner):
            factories["llm_factory"] = session_runner._openai_llm
        factories.setdefault("chat_factory", default_chat_factory(settings, llm_pool))

        def http_corpus(corpus_id: str) -> HttpCorpus:
            base = f"{settings.search_base_url}/corpora/{corpus_id}"
            return HttpCorpus(HttpSearchClient(base, timeout=settings.search_timeout_s), base, settings.search_timeout_s)

        factories.setdefault("corpus_factory", http_corpus)
        team_store = TeamStore(settings.state_dir / "teams.sqlite")
        teams = TeamManager(
            TeamDeps(
                store=team_store,
                pool=slot_pool,
                agent_profiles=agent_profiles,
                harness_profiles=profiles,
                corpora=catalog.cache,
                corpus_factory=factories["corpus_factory"],
                llm_factory=factories.get("llm_factory") or _no_llm,
                chat_factory=factories["chat_factory"],
                trace_dir=settings.state_dir / "traces",
                relay=relay,
            ),
            settings.max_teams,
        )
        for job in team_store.unfinished_jobs():
            try:
                await catalog.ensure(job.task.corpus_id)
            except Exception:  # noqa: BLE001 - the resumed team will fail and report it
                log.exception("corpus %s unavailable for resumed team %s", job.task.corpus_id, job.request_id)
        TELEMETRY.emit(
            "gateway",
            {
                "event": "start",
                "settings": settings.model_dump(mode="json"),
                "relay": relay,
                "llm": summary,
                "serving_env": {k: v for k, v in os.environ.items() if k.startswith(SERVING_ENV)},
                "agent_profiles": {name: p.describe() for name, p in agent_profiles.items()},
            },
        )

        def gauges() -> dict[str, Any]:
            snap = slot_pool.snapshot()
            owners: dict[int, str | None] = snap["slots"]  # type: ignore[assignment]
            return {
                "slots_busy": sum(o is not None for o in owners.values()),
                "slot_owners": owners,
                "slot_waiters": snap["waiting"],
                **manager.counts(),
                **teams.counts(),
            }

        sampler: asyncio.Task[None] | None = None
        if runner is None and settings.telemetry_sample_s > 0:
            servers = {}
            urls = [settings.llm_base_url, *(p.endpoint.base_url for p in agent_profiles.values())]
            for url in urls if settings.llm_backend == "llamacpp" else []:
                if url:
                    u = httpx.URL(url)
                    servers[f"{u.host}:{u.port}"] = url.rstrip("/").removesuffix("/v1")
            sampler = asyncio.create_task(
                Sampler(client, servers, gauges, settings.telemetry_sample_s).run(), name="telemetry-sampler"
            )
        served = summary.get("model_alias")
        await teams.start(lambda job: model_mismatch(served, team_model(job.task.agent_profile)))
        state.update(client=client, catalog=catalog, manager=manager, teams=teams, llm=summary, pool=llm_pool)
        try:
            yield
        finally:
            if sampler is not None:
                sampler.cancel()
            await teams.stop()
            await manager.stop()
            await client.aclose()
            llm_pool.close()
            TELEMETRY.emit("gateway", {"event": "stop"})
            TELEMETRY.configure(None)

    app = FastAPI(title="tsearch-gateway", version="0.1.0", lifespan=lifespan)

    @app.post("/v1/retrievals", status_code=202, response_model=RetrievalJob)
    async def submit(task: WorkerTask, response: Response) -> RetrievalJob:
        if task.profile not in profiles:
            raise HTTPException(422, f"unknown profile {task.profile!r}; known: {sorted(profiles)}")
        existing = await state["manager"].get(task.request_id, 0.0)
        if existing is None or existing.status != "done":
            refuse_wrong_model(profiles[task.profile].config.model)
        try:
            await state["catalog"].ensure(task.corpus_id)
        except KeyError:
            raise HTTPException(422, f"unknown corpus {task.corpus_id!r}") from None
        except httpx.HTTPError as exc:
            raise HTTPException(503, f"search-svc unavailable: {exc!r}", headers={"Retry-After": "10"}) from None
        try:
            job = state["manager"].submit(task)
        except QueueFull:
            raise HTTPException(429, "gateway queue full", headers={"Retry-After": "30"}) from None
        except IdempotencyConflict:
            raise HTTPException(409, f"request_id {task.request_id!r} already used for a different task") from None
        if job.status == "done":
            response.status_code = 200
        return job

    @app.get("/v1/retrievals/{request_id:path}", response_model=RetrievalJob)
    async def get_job(request_id: str, wait_s: float = Query(0.0, ge=0.0, le=120.0)) -> RetrievalJob:
        job = await state["manager"].get(request_id, wait_s)
        if job is None:
            raise HTTPException(404, "unknown request_id")
        return job

    @app.delete("/v1/retrievals/{request_id:path}", response_model=RetrievalJob)
    async def cancel_job(request_id: str) -> RetrievalJob:
        job = state["manager"].cancel(request_id)
        if job is None:
            raise HTTPException(404, "unknown request_id")
        return job

    @app.post("/v1/teams", status_code=202, response_model=TeamJob)
    async def submit_team(task: TeamTask, response: Response) -> TeamJob:
        profile = agent_profiles.get(task.agent_profile)
        if profile is None:
            raise HTTPException(422, f"unknown agent profile {task.agent_profile!r}; known: {sorted(agent_profiles)}")
        if task.collab.enabled and task.collab.delivery == "round_start" and profile.loop != "tsearch":
            raise HTTPException(422, f"collab.delivery round_start needs round-based agents; {profile.name} runs the {profile.loop} loop")
        if settings.slots < 2 and (len(task.agents) > 1 or task.spawn.enabled) and not relay:
            raise HTTPException(422, "teams need at least 2 slots; set SID_GATEWAY_TEAM_RELAY=1 to run agents one at a time")
        existing = await state["teams"].get(task.request_id)
        if existing is None or existing.status != "done":
            refuse_wrong_model(team_model(task.agent_profile))
        try:
            await state["catalog"].ensure(task.corpus_id)
        except KeyError:
            raise HTTPException(422, f"unknown corpus {task.corpus_id!r}") from None
        except httpx.HTTPError as exc:
            raise HTTPException(503, f"search-svc unavailable: {exc!r}", headers={"Retry-After": "10"}) from None
        try:
            job = state["teams"].submit(task)
        except QueueFull:
            raise HTTPException(429, "too many teams in flight", headers={"Retry-After": "30"}) from None
        except IdempotencyConflict:
            raise HTTPException(409, f"request_id {task.request_id!r} already used for a different team") from None
        if job.status == "done":
            response.status_code = 200
        return job

    @app.get("/v1/teams/{request_id:path}/log", response_model=list[TeamEvent])
    async def team_log(
        request_id: str, after: int = Query(-1, ge=-1), limit: int = Query(1000, ge=1, le=10000)
    ) -> list[TeamEvent]:
        if await state["teams"].get(request_id) is None:
            raise HTTPException(404, "unknown request_id")
        return state["teams"].log(request_id, after, limit)

    @app.get("/v1/teams/{request_id:path}", response_model=TeamJob)
    async def get_team(request_id: str, wait_s: float = Query(0.0, ge=0.0, le=120.0)) -> TeamJob:
        if request_id in state["teams"].deferred:
            raise HTTPException(503, state["teams"].deferred[request_id], headers={"Retry-After": "30"})
        job = await state["teams"].get(request_id, wait_s)
        if job is None:
            raise HTTPException(404, "unknown request_id")
        return job

    @app.delete("/v1/teams/{request_id:path}", response_model=TeamJob)
    async def cancel_team(request_id: str) -> TeamJob:
        job = state["teams"].cancel(request_id)
        if job is None:
            raise HTTPException(404, "unknown request_id")
        return job

    @app.get("/v1/slots")
    async def slots() -> dict[str, Any]:
        return {**state["manager"].slots(), "teams": state["teams"].active()}

    @app.get("/v1/info")
    async def info() -> dict[str, Any]:
        lock = json.loads(settings.models_lock.read_text()) if settings.models_lock.exists() else None
        return {
            "service": "tsearch-gateway",
            "schema_version": SCHEMA_VERSION,
            "harness": harness_identity(),
            "profiles": {name: p.describe() for name, p in profiles.items()},
            "agent_profiles": {name: p.describe() for name, p in agent_profiles.items()},
            "team_prompts_sha256": team_prompts_sha256(settings.prompts_dir),
            "team_relay": relay,
            "max_teams": settings.max_teams,
            "llm": {"base_url": settings.llm_base_url, **state["llm"]},
            "models_lock": lock,
            "served_model": served_model(lock, state["llm"]),
            "slots": settings.slots,
            "max_queue": settings.max_queue,
            "search_base_url": settings.search_base_url,
            "llm_timeout_s": settings.llm_timeout_s,
        }

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        client: httpx.AsyncClient = state["client"]
        checks: dict[str, bool] = {}
        for name, url in (
            ("llm", settings.llm_base_url.removesuffix("/v1") + "/health"),
            ("search", settings.search_base_url + "/healthz"),
        ):
            try:
                checks[name] = (await client.get(url, timeout=5.0)).status_code == 200
            except httpx.HTTPError:
                checks[name] = False
        if runner is not None:
            checks["llm"] = True
        if not all(checks.values()):
            raise HTTPException(503, detail=checks)
        return {"status": "ready", **checks}

    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = GatewaySettings()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
