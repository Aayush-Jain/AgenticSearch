"""Turn scheduling across a team's agents.

``free``: agents run as fast as their slots allow (wall-clock interleaving, not reproducible).
``turn_lockstep``: before a model call an agent waits while it is more than ``max_turn_lead``
turns ahead of the slowest running agent, so message timing depends on turn counts only.
``sim_latency``: every agent carries a simulated clock advanced by a latency profile (prefill of
new prompt tokens, decode, searches); an agent waits while its clock is more than ``max_lead_s``
ahead of the slowest running agent, and a message is visible to its recipient only once the
recipient's clock has passed the message's send time.

Only agents in state ``running`` count as "slowest": pending agents (no slot yet) and agents
blocked in a wait or a tree await never hold others back, so scheduling cannot deadlock a team.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sid_contracts import ScheduleConfig

if TYPE_CHECKING:
    from .bus import AgentRecord, TeamBus


class Scheduler:
    def __init__(self, cfg: ScheduleConfig, bus: TeamBus) -> None:
        self.cfg = cfg
        self.bus = bus

    @property
    def simulated(self) -> bool:
        return self.cfg.mode == "sim_latency"

    def clock(self, rec: AgentRecord) -> float | None:
        return rec.clock if self.simulated else None

    def _ahead(self, rec: AgentRecord) -> bool:
        others = [a for a in self.bus.agents.values() if a.agent_id != rec.agent_id and a.state == "running"]
        if not others:
            return False
        if self.cfg.mode == "turn_lockstep":
            return rec.turns - min(a.turns for a in others) > self.cfg.max_turn_lead
        return rec.clock - min(a.clock for a in others) > self.cfg.max_lead_s

    def gate(self, rec: AgentRecord) -> str | None:
        """Blocks until ``rec`` may make its next model call; returns a stop reason if stopped."""
        if self.cfg.mode == "free":
            return None
        with self.bus.cond:
            held = self._ahead(rec)
            if held:
                self.bus.event("schedule_hold", rec.agent_id, turns=rec.turns, clock=round(rec.clock, 3))
        if held:
            self.bus.wait_until(lambda: not self._ahead(rec), None, stop=rec.control.check)
        return rec.control.check()

    def advance(self, rec: AgentRecord, new_prompt_tokens: int, completion_tokens: int, searches: int) -> None:
        if not self.simulated:
            return
        lat = self.cfg.latency
        dt = new_prompt_tokens / lat.prefill_tok_s + completion_tokens / lat.decode_tok_s + searches * lat.search_ms / 1000
        with self.bus.cond:
            rec.clock += dt
            self.bus.cond.notify_all()
