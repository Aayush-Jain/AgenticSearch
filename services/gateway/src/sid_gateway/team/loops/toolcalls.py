"""Text tool calls: Hermes ``<tool_call>{json}</tool_call>`` blocks (SearchSwarm's native format, and
the fallback when a server returns tool calls as text instead of parsed ``tool_calls``)."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any

_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


@dataclass
class Call:
    id: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    error: str | None = None


def _loads(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        pass
    repaired = _TRAILING_COMMA.sub(r"\1", text)
    try:
        return json.loads(repaired)
    except ValueError:
        pass
    pythonish = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", re.sub(r"\bnull\b", "None", repaired)))
    return ast.literal_eval(pythonish)


def parse_text_calls(content: str, id_prefix: str) -> list[Call]:
    calls: list[Call] = []
    for n, block in enumerate(_BLOCK.findall(content or "")):
        raw = block.strip()
        cid = f"{id_prefix}{n}"
        if not raw:
            continue
        try:
            parsed = _loads(raw)
        except (ValueError, SyntaxError) as exc:
            calls.append(Call(cid, "", raw=raw, error=f"tool call is not valid JSON ({exc.__class__.__name__})"))
            continue
        if not isinstance(parsed, dict) or not parsed.get("name"):
            calls.append(Call(cid, "", raw=raw, error='a tool call needs a JSON object with "name" and "arguments"'))
            continue
        args = parsed.get("arguments", {})
        if isinstance(args, str):
            try:
                args = _loads(args)
            except (ValueError, SyntaxError):
                args = {}
        calls.append(Call(cid, str(parsed["name"]), args if isinstance(args, dict) else {}, raw))
    return calls


def strip_calls(content: str) -> str:
    return _BLOCK.sub("", content or "").strip()


def hermes_tools_block(schemas: list[dict[str, Any]]) -> str:
    """The tools section SearchSwarm renders into its system prompt (harness/prompt.py)."""
    if not schemas:
        return ""
    lines = [json.dumps(t, ensure_ascii=False, separators=(", ", ": ")) for t in schemas]
    return (
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n" + "\n".join(lines) + "\n</tools>\n\n"
        "For each function call, return a json object with function name and arguments within "
        "<tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        "</tool_call>"
    )
