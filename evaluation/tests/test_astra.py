from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
from test_scoring import DS, REGISTRY

from sid_eval.astra import AstraSpec, answer_match, audit, codex_command, prompt_for
from sid_eval.bm25_mcp import SearchServer, register_agent
from sid_eval.scoring import score_query


def server(max_searches: int = 2, agent: int = 1, max_agents: int = 1) -> tuple[SearchServer, io.StringIO]:
    def search(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        hits = [{"doc_id": f"d{i}", "snippet": f"text {i}", "score": 1.0 / i} for i in range(1, body["top_k"] + 1)]
        return httpx.Response(200, json={"result": hits})

    log = io.StringIO()
    client = httpx.Client(transport=httpx.MockTransport(search), base_url="http://search")
    return SearchServer(client, "toy-v1", log, max_searches, agent, max_agents), log


def call(s: SearchServer, i: int, **arguments: object) -> dict:
    msg = {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": "search_corpus", "arguments": arguments}}
    return s.handle(msg)["result"]


def test_mcp_handshake_search_budget_and_log() -> None:
    s, log = server(max_searches=2)
    init = s.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
    assert init["result"]["protocolVersion"] == "2025-03-26"
    assert s.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert s.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"][0]["name"] == "search_corpus"
    hits = json.loads(call(s, 3, query="q", top_k=50)["content"][0]["text"])
    assert [h["doc_id"] for h in hits] == [f"d{i}" for i in range(1, 11)]
    assert not call(s, 4, query="q2")["isError"]
    assert call(s, 5, query="q3")["isError"]
    lines = [json.loads(line) for line in log.getvalue().splitlines()]
    assert [line.get("event") or line.get("refused") or line["n"] for line in lines] == ["init", 1, 2, "budget"]
    assert s.handle({"jsonrpc": "2.0", "id": 6, "method": "resources/read"})["error"]["code"] == -32601


def test_agents_beyond_the_cap_may_not_search(tmp_path: Path) -> None:
    registry = tmp_path / "agents.txt"
    assert [register_agent(registry) for _ in range(4)] == [1, 2, 3, 4]
    s, _ = server(agent=4, max_agents=3)
    assert "Agent limit" in call(s, 1, query="q")["content"][0]["text"]


def test_codex_command_is_locked_down_and_closed_book_has_no_tools(tmp_path: Path) -> None:
    spec = AstraSpec("e", "bcp", "dev:6-10")
    cmd = codex_command("codex", spec, "astra-1", tmp_path, tmp_path)
    flat = " ".join(cmd)
    for flag in ("--ignore-user-config", "--ephemeral", "web_search=\"disabled\"", "features.shell_tool=false",
                 "features.memories=false", "features.plugins=false", "-s read-only", "mcp_servers.bm25"):  # fmt: skip
        assert flag in flat
    assert '"--max-agents", "1"' in flat
    assert '"--max-agents", "3"' in " ".join(codex_command("codex", spec, "astra-n", tmp_path, tmp_path))
    assert "mcp_servers" not in " ".join(codex_command("codex", spec, "astra-closed", tmp_path, tmp_path))
    assert "do not spawn" in prompt_for(spec, "astra-1", "Q") and "at most 2" in prompt_for(spec, "astra-n", "Q")


def test_audit_flags_anything_beyond_the_bm25_tool(tmp_path: Path) -> None:
    def item(**kw: object) -> str:
        return json.dumps({"type": "item.completed", "item": kw})

    events = tmp_path / "events.jsonl"
    events.write_text(
        "\n".join([
            item(type="mcp_tool_call", server="bm25", tool="search_corpus"),
            item(type="mcp_tool_call", server="codex", tool="list_mcp_resources"),
            item(type="agent_message", text='{"doc_ids": ["d1"], "answer": "x"}'),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 2}}),
        ])
    )  # fmt: skip
    clean = audit(events)
    assert clean["violations"] == [] and clean["usage"] == {"input_tokens": 10, "output_tokens": 2}
    assert json.loads(clean["final"])["doc_ids"] == ["d1"]
    with events.open("a") as f:
        f.write("\n" + item(type="web_search", query="x") + "\n" + item(type="mcp_tool_call", server="web", tool="get"))
    assert audit(events)["violations"] == ["web_search", "mcp:web.get"]


def test_answer_match_and_external_rows_score() -> None:
    assert answer_match("The Beatles.", "beatles") and answer_match("Paris, France", "Paris")
    assert not answer_match("London", "Paris") and answer_match("x", None) is None
    row = {
        "query_id": "q1", "variant": "astra-1", "agent": "external", "status": "ok", "doc_ids": ["d1", "d5"],
        "retrieved_docids": ["d1", "d5", "d9"], "ext_agents": 1, "search_calls": 3, "elapsed_ms": 5.0,
        "usage": {"input_tokens": 100, "output_tokens": 10},
    }  # fmt: skip
    rec = score_query("q1", row, DS, REGISTRY)
    assert rec["recall@10"] == 0.5 and rec["trajectory_recall"] == 1.0 and rec["search_calls"] == 3
