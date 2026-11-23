"""BM25 search over a local corpus as an MCP stdio server, the only tool given to external agents.

It calls the same search-svc endpoint and snippet bound that T-Search's ``search_corpus`` uses and
logs every call. Codex starts one server process per agent (sub-agents included), so the search
budget is per process, and the agent cap is enforced through a registry file shared by the
processes of one run: agents beyond the cap are refused every search.

    python -m sid_eval.bm25_mcp --corpus bcp-v1 --log searches.jsonl --max-searches 70 \
        --registry agents.txt --max-agents 3
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, TextIO

import httpx

PROTOCOL_VERSION = "2025-06-18"
MAX_TOP_K = 10
TOOL = {
    "name": "search_corpus",
    "description": (
        "BM25 keyword search over the document corpus. Returns up to top_k items as {doc_id, snippet, score}; "
        "the snippet is the beginning of the document (about 512 tokens). Parallel calls are allowed: issue "
        "several searches at once to cover independent angles."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query string."},
            "top_k": {
                "type": "integer",
                "description": f"Number of results to return (1-{MAX_TOP_K}).",
                "default": 5,
                "minimum": 1,
                "maximum": MAX_TOP_K,
            },
        },
        "required": ["query"],
    },
}


def register_agent(registry: Path) -> int:
    """This process's 1-based agent number within the run."""
    with registry.open("a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        n = sum(1 for line in f if line.strip()) + 1
        f.write(f"{os.getpid()}\n")
        f.flush()
        return n


class SearchServer:
    def __init__(
        self, client: httpx.Client, corpus_id: str, log: TextIO, max_searches: int, agent: int = 1, max_agents: int = 1
    ) -> None:
        self.client = client
        self.corpus_id = corpus_id
        self.log = log
        self.max_searches = max_searches
        self.agent = agent
        self.over_cap = agent > max_agents
        self.searches = 0

    def _record(self, entry: dict[str, Any]) -> None:
        line = {"t": time.time(), "pid": os.getpid(), "agent": self.agent, **entry}
        self.log.write(json.dumps(line, ensure_ascii=False) + "\n")
        self.log.flush()

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name != TOOL["name"]:
            return _text(f"unknown tool {name!r}", error=True)
        query = str(args.get("query", "")).strip()
        try:
            top_k = max(1, min(int(args.get("top_k", 5)), MAX_TOP_K))
        except (TypeError, ValueError):
            top_k = 5
        if not query:
            return _text("query must not be empty", error=True)
        if self.over_cap:
            self._record({"query": query, "refused": "agent_cap"})
            return _text("Agent limit reached: this agent may not search. Report back to the agent that started you.", True)
        if self.searches >= self.max_searches:
            self._record({"query": query, "refused": "budget"})
            return _text(f"Search budget exhausted ({self.max_searches} searches). Give your final answer now.", True)
        self.searches += 1
        try:
            r = self.client.post(f"/corpora/{self.corpus_id}/search", json={"query": query, "top_k": top_k})
            r.raise_for_status()
            hits = r.json()["result"]
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            self._record({"n": self.searches, "query": query, "top_k": top_k, "error": repr(exc)[:300]})
            return _text(f"search failed: {exc!r}"[:300], error=True)
        self._record({"n": self.searches, "query": query, "top_k": top_k, "doc_ids": [h["doc_id"] for h in hits]})
        body = [{"doc_id": h["doc_id"], "snippet": h["snippet"], "score": round(h["score"], 3)} for h in hits]
        return _text(json.dumps(body, ensure_ascii=False))

    def handle(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """One JSON-RPC message in, the response out (None for notifications)."""
        if "id" not in msg:
            return None
        method, params = msg.get("method"), msg.get("params") or {}
        if method == "initialize":
            self._record({"event": "init", "over_cap": self.over_cap})
            result: dict[str, Any] = {
                "protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "bm25", "version": "1.0"},
            }
        elif method == "tools/list":
            result = {"tools": [TOOL]}
        elif method == "tools/call":
            result = self.call(params.get("name", ""), params.get("arguments") or {})
        elif method == "ping":
            result = {}
        else:
            return {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": f"no method {method}"}}
        return {"jsonrpc": "2.0", "id": msg["id"], "result": result}


def _text(text: str, error: bool = False) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": error}


def main() -> None:
    p = argparse.ArgumentParser(prog="bm25-mcp")
    p.add_argument("--search", default="http://127.0.0.1:8100")
    p.add_argument("--corpus", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--max-searches", type=int, required=True, help="per agent")
    p.add_argument("--registry", required=True, help="file shared by the agents of one run")
    p.add_argument("--max-agents", type=int, required=True)
    args = p.parse_args()
    agent = register_agent(Path(args.registry))
    with httpx.Client(base_url=args.search, timeout=60.0) as client, open(args.log, "a", encoding="utf-8") as log:
        server = SearchServer(client, args.corpus, log, args.max_searches, agent, args.max_agents)
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                reply = server.handle(json.loads(line))
            except json.JSONDecodeError:
                reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
            if reply is not None:
                sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    main()
