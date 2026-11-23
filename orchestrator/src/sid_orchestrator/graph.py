"""LangGraph run graph.

Worker variants: init_run -> plan -> Send(run_worker)* -> fuse_rrf -> [assess -> run_worker -> fuse_rrf] -> finalize.
Team variants:   init_run -> plan -> run_team -> fuse_rrf -> finalize.

State holds only JSON-safe dicts (validated through sid_contracts models at node boundaries), so
checkpoints are plain data. Clients live in the runtime context, never in state.
"""

from __future__ import annotations

import operator
import time
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from sid_contracts import (
    AgentSpec,
    AssessDecision,
    CollabConfig,
    Plan,
    RankedChunk,
    RunOutput,
    SpawnConfig,
    TeamResult,
    TeamTask,
    Usage,
    WorkerResult,
    WorkerTask,
)

from .config import RunConfig
from .coordinator import Coordinator, d_query, dedup_assignments, is_duplicate
from .fusion import rrf
from .reading import DocSource, deep_assess
from .runners import GatewayUnavailable, TeamRunner, WorkerRunner

TEAM_ID = "team"

# --------------------------------------------------------------------------- state


def keep_latest_attempt(left: dict[str, dict] | None, right: dict[str, dict] | None) -> dict[str, dict]:
    """Results keyed by task_id; a later attempt supersedes an earlier one, never the reverse."""
    out = dict(left or {})
    for task_id, result in (right or {}).items():
        current = out.get(task_id)
        if current is None or result["attempt"] >= current["attempt"]:
            out[task_id] = result
    return out


def merge_tasks(left: list[dict] | None, right: list[dict] | None) -> list[dict]:
    out = {t["task_id"]: t for t in left or []}
    for t in right or []:
        out[t["task_id"]] = t
    return list(out.values())


class RunState(TypedDict, total=False):
    run_id: str
    query_id: str | None
    question: str
    config: dict[str, Any]
    started_at: float
    plan: dict[str, Any] | None
    plan_source: str
    plan_seed: dict[str, Any] | None
    tasks: Annotated[list[dict[str, Any]], merge_tasks]
    results: Annotated[dict[str, dict[str, Any]], keep_latest_attempt]
    fused: list[dict[str, Any]]
    assessed: bool
    assessment: dict[str, Any] | None
    coordinator_calls: Annotated[list[dict[str, Any]], operator.add]
    events: Annotated[list[dict[str, Any]], operator.add]
    team: dict[str, Any] | None
    initial_ids: list[str]
    output: dict[str, Any]


class WorkerInput(TypedDict):
    task: dict[str, Any]
    config: dict[str, Any]


@dataclass
class Deps:
    runner: WorkerRunner
    coordinator: Coordinator | None = None
    team_runner: TeamRunner | None = None
    docs: DocSource | None = None


def _event(kind: str, **data: Any) -> dict[str, Any]:
    return {"t": round(time.time(), 3), "kind": kind, **data}


def _cfg(state: RunState | WorkerInput) -> RunConfig:
    return RunConfig.model_validate(state["config"])


def _task(state: RunState, cfg: RunConfig, task_id: str, query: str, focus: str | None) -> dict[str, Any]:
    return WorkerTask(
        run_id=state["run_id"],
        task_id=task_id,
        query=query,
        focus=focus,
        corpus_id=cfg.corpus_id,
        profile=cfg.profile,
        deadline_s=cfg.deadline_s,
    ).model_dump(mode="json")


# --------------------------------------------------------------------------- nodes


async def init_run(state: RunState) -> dict[str, Any]:
    cfg = _cfg(state)
    events = [_event("init", variant=cfg.variant, max_agents=cfg.max_agents, planner=cfg.planner)]
    seeded = state.get("results", {})
    if seeded:
        events.append(_event("seeded", task_ids=sorted(seeded), from_runs=sorted({r["run_id"] for r in seeded.values()})))
    return {"started_at": time.time(), "assessed": False, "events": events}


async def plan(state: RunState, runtime: Runtime[Deps]) -> dict[str, Any]:
    cfg = _cfg(state)
    question = state["question"]
    if cfg.planner == "single" or (cfg.team is not None and cfg.team.start == "root"):
        task_id = "w0" if cfg.team is None else "root"
        return {"plan_source": "single", "plan": None, "tasks": [_task(state, cfg, task_id, question, None)]}
    if cfg.planner == "replicate" or (cfg.team is not None and cfg.team.start == "replicate"):
        if cfg.team is not None:
            n = min(cfg.team.n_agents or cfg.team_cap, cfg.team_cap)
        else:
            n = cfg.matched_agents if cfg.kind == "matched" else cfg.max_agents
        assert n is not None
        return {
            "plan_source": "replicate",
            "plan": None,
            "tasks": [_task(state, cfg, f"w{i}", question, None) for i in range(n)],
        }

    seed = state.get("plan_seed")
    if seed:
        return {
            "plan_source": seed["plan_source"],
            "plan": seed["plan"],
            "tasks": [t | {"run_id": state["run_id"]} for t in seed["tasks"]],
            "events": [_event("wave_reused", from_run=seed["from"], task_ids=[t["task_id"] for t in seed["tasks"]])],
        }
    coordinator = runtime.context.coordinator
    if coordinator is None:
        raise RuntimeError(f"variant {cfg.variant} needs a coordinator")
    cap = cfg.initial_cap
    proposed, call = await coordinator.plan(question, cap)
    events: list[dict[str, Any]] = []
    if proposed is None:
        events.append(_event("plan_fallback", error=call.error))
        return {
            "plan_source": "fallback",
            "plan": None,
            "tasks": [_task(state, cfg, "w0", question, None)],
            "coordinator_calls": [call.summary()],
            "events": events,
        }
    assignments = proposed.assignments
    if len(assignments) > cap:
        events.append(_event("cap_hit", where="plan", proposed=len(assignments), cap=cap))
        assignments = assignments[:cap]
    if proposed.num_agents != len(proposed.assignments):
        events.append(_event("num_agents_mismatch", declared=proposed.num_agents, listed=len(proposed.assignments)))
    kept, dropped = dedup_assignments(assignments, cfg.dedup_jaccard)
    if dropped:
        events.append(_event("plan_dedup", dropped=[a.focus for a in dropped]))
    final = Plan(num_agents=len(kept), rationale=proposed.rationale, assignments=kept)
    return {
        "plan_source": "qwen",
        "plan": final.model_dump(mode="json"),
        "tasks": [_task(state, cfg, f"w{i}", d_query(question, a.focus), a.focus) for i, a in enumerate(kept)],
        "coordinator_calls": [call.summary()],
        "events": events,
    }


async def solo_team(runner: TeamRunner, task: WorkerTask, agent_profile: str) -> WorkerResult:
    """A worker task run as a one-agent gateway team (no mailbox, no spawning), so any generic-loop
    agent profile can stand in for a T-Search worker. The team id is the task id, so the request id
    stays a function of the task and a restarted orchestrator re-attaches to it."""
    team = TeamTask(
        run_id=task.run_id,
        team_id=task.task_id,
        attempt=task.attempt,
        question=task.query,
        corpus_id=task.corpus_id,
        agent_profile=agent_profile,
        agents=[AgentSpec(name=task.task_id, query=task.query, focus=task.focus)],
        collab=CollabConfig(enabled=False),
        spawn=SpawnConfig(enabled=False, max_agents=1),
        deadline_s=task.deadline_s,
    )
    out = await runner.run(team)
    agent = next((a for a in out.agents if a.agent_id == task.task_id), None)
    if agent is None or agent.result is None:
        return WorkerResult(
            run_id=task.run_id,
            task_id=task.task_id,
            attempt=task.attempt,
            corpus_id=task.corpus_id,
            profile=agent_profile,
            status="error",
            error=out.error or "no_agent_result",
        )
    return agent.result.model_copy(update={"run_id": task.run_id, "task_id": task.task_id, "attempt": task.attempt})


async def run_worker(payload: WorkerInput, runtime: Runtime[Deps]) -> dict[str, Any]:
    """Runs one task; retries (as new attempts) only when the gateway itself is unavailable."""
    cfg = _cfg(payload)
    task = WorkerTask.model_validate(payload["task"])
    worker_profile = cfg.definition.worker_profile
    team_runner = runtime.context.team_runner
    if worker_profile and team_runner is None:
        raise RuntimeError(f"variant {cfg.variant} runs its workers as {worker_profile} teams and needs a team runner")
    events: list[dict[str, Any]] = []
    for attempt in range(task.attempt, task.attempt + cfg.max_attempts):
        current = task.model_copy(update={"attempt": attempt})
        try:
            if worker_profile:
                assert team_runner is not None
                result = await solo_team(team_runner, current, worker_profile)
            else:
                result = await runtime.context.runner.run(current)
        except GatewayUnavailable as exc:
            events.append(_event("gateway_unavailable", task_id=task.task_id, attempt=attempt, error=str(exc)))
            continue
        events.append(
            _event(
                "worker_done",
                task_id=task.task_id,
                attempt=attempt,
                status=result.status,
                termination=result.termination_reason,
                n_ranked=len(result.ranked),
                elapsed_ms=round(result.elapsed_ms),
            )
        )
        return {"results": {task.task_id: result.model_dump(mode="json")}, "events": events}
    failed = WorkerResult(
        run_id=task.run_id,
        task_id=task.task_id,
        attempt=task.attempt + cfg.max_attempts - 1,
        corpus_id=task.corpus_id,
        profile=task.profile,
        status="error",
        error="gateway_unavailable",
    )
    return {"results": {task.task_id: failed.model_dump(mode="json")}, "events": events}


def team_task(state: RunState, cfg: RunConfig, attempt: int = 1) -> TeamTask:
    """The team job for this run: a pure function of the checkpointed plan, so a resumed run
    re-submits the identical task (same request id) and re-attaches to the running team."""
    assert cfg.team is not None
    initial_ids = state.get("initial_ids")
    initial = [WorkerTask.model_validate(t) for t in state["tasks"] if initial_ids is None or t["task_id"] in initial_ids]
    return TeamTask(
        run_id=state["run_id"],
        team_id=TEAM_ID,
        attempt=attempt,
        question=state["question"],
        corpus_id=cfg.corpus_id,
        agent_profile=cfg.team.agent_profile,
        agents=[AgentSpec(name=t.task_id, query=t.query, focus=t.focus) for t in initial],
        collab=cfg.team.collab,
        spawn=cfg.team.spawn.model_copy(update={"max_agents": cfg.team_cap}),
        schedule=cfg.team.schedule,
        deadline_s=cfg.deadline_s,
    )


async def run_team(state: RunState, runtime: Runtime[Deps]) -> dict[str, Any]:
    """Runs the whole team as one gateway job; retries (as new attempts) only when the gateway itself
    is unavailable. Spawned agents come back as extra tasks and results."""
    cfg = _cfg(state)
    runner = runtime.context.team_runner
    if runner is None:
        raise RuntimeError(f"variant {cfg.variant} needs a team runner")
    initial_ids = [t["task_id"] for t in state["tasks"]]
    events: list[dict[str, Any]] = []
    result: TeamResult | None = None
    for attempt in range(1, cfg.max_attempts + 1):
        task = team_task(state, cfg, attempt)
        try:
            result = await runner.run(task)
            break
        except GatewayUnavailable as exc:
            events.append(_event("gateway_unavailable", task_id=TEAM_ID, attempt=attempt, error=str(exc)))
    if result is None:
        failed = {
            t["task_id"]: WorkerResult(
                run_id=state["run_id"],
                task_id=t["task_id"],
                attempt=cfg.max_attempts,
                corpus_id=cfg.corpus_id,
                profile=cfg.team.agent_profile if cfg.team else cfg.profile,
                status="error",
                error="gateway_unavailable",
            ).model_dump(mode="json")
            for t in state["tasks"]
        }
        return {"results": failed, "initial_ids": initial_ids, "events": events}

    by_id = {t["task_id"]: t for t in state["tasks"]}
    tasks, results = [], {}
    for agent in result.agents:
        if agent.agent_id not in by_id:
            tasks.append(
                WorkerTask(
                    run_id=state["run_id"],
                    task_id=agent.agent_id,
                    attempt=agent.attempt,
                    query=agent.query,
                    focus=agent.focus,
                    corpus_id=cfg.corpus_id,
                    profile=result.agent_profile,
                    deadline_s=cfg.deadline_s,
                ).model_dump(mode="json")
            )
        if agent.result is not None:
            results[agent.agent_id] = agent.result.model_dump(mode="json")
    stripped = result.model_copy(update={"agents": [a.model_copy(update={"result": None}) for a in result.agents]})
    events.append(
        _event(
            "team_done",
            status=result.status,
            stop_reason=result.stop_reason,
            agents=len(result.agents),
            spawned=sum(a.spawned for a in result.agents),
            messages=len(result.messages),
            abstained=[a.agent_id for a in result.agents if a.abstained],
            restarts=result.restarts,
            elapsed_ms=round(result.elapsed_ms),
        )
    )
    return {
        "tasks": tasks,
        "results": results,
        "initial_ids": initial_ids,
        "team": stripped.model_dump(mode="json"),
        "events": events,
    }


async def fuse_rrf(state: RunState) -> dict[str, Any]:
    cfg = _cfg(state)
    results = state.get("results", {})
    events: list[dict[str, Any]] = []
    if cfg.team is not None and cfg.team.fusion == "root":
        root = (state.get("initial_ids") or [t["task_id"] for t in state["tasks"]])[0]
        if results.get(root, {}).get("ranked"):
            results = {root: results[root]}
        else:
            events.append(_event("root_report_empty", root=root, fused_from=sorted(results)))
    rankings = {task_id: [RankedChunk.model_validate(c) for c in r["ranked"]] for task_id, r in results.items()}
    fused = rrf(rankings, k=cfg.rrf_k, depth=cfg.fused_k)
    return {"fused": [f.model_dump(mode="json") for f in fused], "events": events}


async def assess(state: RunState, runtime: Runtime[Deps]) -> dict[str, Any]:
    cfg = _cfg(state)
    tasks = state["tasks"]
    remaining = cfg.total_cap - len(tasks)
    if remaining <= 0:
        return {"assessed": True, "events": [_event("cap_hit", where="assess", used=len(tasks), cap=cfg.total_cap)]}
    coordinator = runtime.context.coordinator
    if coordinator is None:
        raise RuntimeError("D2 needs a coordinator")

    foci = [t["focus"] or state["question"] for t in tasks]
    calls: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    decision: AssessDecision | None = None
    error: str | None = None
    brief = cfg.deep_assess is None
    if cfg.deep_assess is not None:
        if runtime.context.docs is None:
            raise RuntimeError(f"variant {cfg.variant} needs a document source for deep_assess")
        reading = await deep_assess(
            coordinator,  # type: ignore[arg-type]
            runtime.context.docs,
            cfg.deep_assess,
            cfg.corpus_id,
            state["question"],
            state["fused"],
            tasks,
            state.get("results", {}),
            min(remaining, 1),
        )
        calls += [c.summary() for c in reading.calls]
        events.append(_event("assess_reading", **reading.event))
        decision, error = reading.decision, reading.calls[-1].error
        if reading.no_clues:
            events.append(_event("deep_assess_fallback", error=error))
            brief = True
    if brief:
        unresolved: list[str] = []
        for r in state.get("results", {}).values():
            unresolved.extend(u for u in r["unresolved_concepts"] if u not in unresolved)
        evidence = [(f["doc_id"], f["text"][: cfg.assess_evidence_chars]) for f in state["fused"][: cfg.assess_evidence_docs]]
        decision, call = await coordinator.assess(state["question"], foci, unresolved[:20], evidence, remaining)
        calls.append(call.summary())
        error = call.error

    update: dict[str, Any] = {"assessed": True, "coordinator_calls": calls}
    if decision is None:
        return update | {"events": [*events, _event("assess_invalid", error=error)]}
    update["assessment"] = decision.model_dump(mode="json")
    if decision.stop:
        return update | {"events": [*events, _event("assess_stop")]}
    if decision.followup is None:
        return update | {"events": [*events, _event("assess_no_followup")]}
    focus = decision.followup.focus
    if is_duplicate(focus, foci, cfg.dedup_jaccard):
        return update | {"events": [*events, _event("followup_duplicate", focus=focus)]}
    task = _task(state, cfg, "f0", d_query(state["question"], focus), focus)
    return update | {"tasks": [task], "events": [*events, _event("followup_admitted", focus=focus)]}


async def finalize(state: RunState) -> dict[str, Any]:
    cfg = _cfg(state)
    results = [WorkerResult.model_validate(r) for r in state.get("results", {}).values()]
    attempts = {r.task_id: r.attempt for r in results}
    tasks = [WorkerTask.model_validate(t | {"attempt": attempts.get(t["task_id"], 1)}) for t in state["tasks"]]
    fused = state.get("fused", [])
    team = TeamResult.model_validate(state["team"]) if state.get("team") else None
    if team is not None:
        status = "ok" if team.status == "ok" and fused else "partial" if fused else "failed"
    elif results and all(r.status == "ok" for r in results):
        status = "ok"
    elif fused:
        status = "partial"
    else:
        status = "failed"
    output = RunOutput(
        run_id=state["run_id"],
        query_id=state.get("query_id"),
        question=state["question"],
        corpus_id=cfg.corpus_id,
        variant=cfg.variant,
        max_agents=cfg.max_agents,
        status=status,
        plan=Plan.model_validate(state["plan"]) if state.get("plan") else None,
        plan_source=state.get("plan_source", ""),
        assessment=AssessDecision.model_validate(state["assessment"]) if state.get("assessment") else None,
        tasks=tasks,
        results=sorted(results, key=lambda r: r.task_id),
        fused=fused,
        usage=Usage.total(r.usage for r in results),
        coordinator_usage={"calls": state.get("coordinator_calls", [])},
        events=state.get("events", []),
        elapsed_ms=(time.time() - state["started_at"]) * 1000,
        team=team,
    )
    return {"output": output.model_dump(mode="json")}


# --------------------------------------------------------------------------- routing


def _pending_sends(state: RunState) -> list[Send]:
    done = state.get("results", {})
    return [
        Send("run_worker", WorkerInput(task=t, config=state["config"]))
        for t in state["tasks"]
        if t["task_id"] not in done
    ]


def dispatch_workers(state: RunState) -> list[Send] | str:
    if _cfg(state).team is not None:
        return "run_team" if not state.get("team") else "fuse_rrf"
    return _pending_sends(state) or "fuse_rrf"


def after_fuse(state: RunState) -> str:
    if _cfg(state).definition.followup and not state.get("assessed"):
        return "assess"
    return "finalize"


def after_assess(state: RunState) -> list[Send] | str:
    return _pending_sends(state) or "finalize"


def build_graph(checkpointer: Any = None) -> CompiledStateGraph:
    g = StateGraph(RunState, context_schema=Deps)
    g.add_node("init_run", init_run)
    g.add_node("plan", plan)
    g.add_node("run_worker", run_worker, input_schema=WorkerInput)
    g.add_node("run_team", run_team)
    g.add_node("fuse_rrf", fuse_rrf)
    g.add_node("assess", assess)
    g.add_node("finalize", finalize)
    g.add_edge(START, "init_run")
    g.add_edge("init_run", "plan")
    g.add_conditional_edges("plan", dispatch_workers, ["run_worker", "run_team", "fuse_rrf"])
    g.add_edge("run_worker", "fuse_rrf")
    g.add_edge("run_team", "fuse_rrf")
    g.add_conditional_edges("fuse_rrf", after_fuse, ["assess", "finalize"])
    g.add_conditional_edges("assess", after_assess, ["run_worker", "finalize"])
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
