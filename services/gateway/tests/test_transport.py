"""Upstream OpenAILLMClient through the recording transport against a mocked llama-server."""

from __future__ import annotations

import json

import httpx
from openai import OpenAI
from retriever_agent import AgentConfig, OpenAILLMClient

from sid_gateway.instrumentation import CallLedger, RecordingTransport

COMPLETION = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "t-tech/T-Search",
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "reasoning_content": "I should search.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "search_corpus", "arguments": '{"query": "x"}'},
                    }
                ],
            },
        }
    ],
    "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
    "timings": {"prompt_n": 20, "cache_n": 100, "prompt_ms": 12.5, "predicted_n": 30, "predicted_ms": 300.0},
}


def test_slot_pinning_and_timings_are_recorded_without_touching_messages():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=COMPLETION)

    ledger = CallLedger()
    client = httpx.Client(transport=RecordingTransport(httpx.MockTransport(handler), slot_id=1, ledger=ledger))
    config = AgentConfig(model="t-tech/T-Search")
    llm = OpenAILLMClient(
        ["http://llm/v1"], config, openai_factory=lambda **kw: OpenAI(**kw, http_client=client, max_retries=0)
    )
    messages = [{"role": "user", "content": "q"}]
    message, usage = llm.call(messages, tools=[])

    assert message.tool_calls[0].function.name == "search_corpus"
    assert message.reasoning_content == "I should search."
    assert usage.prompt_tokens == 120
    body = seen[0]
    assert body["id_slot"] == 1 and body["cache_prompt"] is True
    assert body["messages"] == messages
    assert body["temperature"] == 0.7 and body["top_p"] == 1.0 and body["max_tokens"] == 16384
    usage_total = ledger.usage()
    assert usage_total.processed_prompt_tokens == 20 and usage_total.cached_prompt_tokens == 100
    assert ledger.http_calls[0]["finish_reason"] == "tool_calls"
