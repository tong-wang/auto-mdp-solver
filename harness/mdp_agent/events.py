"""One event log for every brain.

The host's own stream is kept verbatim (``transcript.jsonl``); this module
reduces it to the events the launcher and ``report`` act on, so that a row
from one brain has the same columns as a row from another. Timestamps are
stamped on receipt — the streams carry none of their own.

Event kinds (all carry ``t``, seconds since launch):

    init         session_id, model
    text         assistant prose (snippet)
    tool_call    id, name, summary — plus ``command`` for shell calls
    gate         a tool_call that is ``python -m mdp_stage <dir> --for <op>``
    stall_ask    a tool_call that asks the human (the brain's ask tool)
    tool_result  tool_use_id, is_error, snippet
    usage        input, output, cache_read, cache_create (one API call)
    result       subtype, num_turns, cost_usd, duration_ms, is_error, text
"""

from __future__ import annotations

import json
import re
import shlex

ASK_TOOLS = {"AskUserQuestion"}
SHELL_TOOLS = {"Bash"}
_GATE = re.compile(r"-m\s+mdp_stage\s+(\S+)(?:.*?--for\s+(\w+))?")
SNIPPET = 200


def _snip(text, n: int = SNIPPET) -> str:
    s = str(text or "")
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _result_text(block: dict) -> str:
    c = block.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return " ".join(
            x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text"
        )
    return ""


def gate_from_command(command: str) -> tuple[str, str | None] | None:
    """``(domain_arg, op)`` when the command runs the stage gate, else None;
    ``op`` is None for the bare stage table."""
    m = _GATE.search(command)
    if not m:
        return None
    return m.group(1), m.group(2)


def events_from_claude_line(line: str, t: float) -> list[dict]:
    """Normalize one line of Claude Code's ``stream-json`` output. Unknown
    or unparsable lines yield nothing — the raw transcript keeps them."""
    line = line.strip()
    if not line:
        return []
    try:
        d = json.loads(line)
    except ValueError:
        return []
    if not isinstance(d, dict):
        return []
    kind = d.get("type")
    out: list[dict] = []
    if kind == "system" and d.get("subtype") == "init":
        out.append({"t": t, "kind": "init", "session_id": d.get("session_id"),
                    "model": d.get("model")})
    elif kind == "assistant":
        msg = d.get("message") or {}
        for block in msg.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                out.append({"t": t, "kind": "text", "snippet": _snip(block.get("text"))})
            elif block.get("type") == "tool_use":
                name = block.get("name") or ""
                inp = block.get("input") or {}
                ev = {"t": t, "kind": "tool_call", "id": block.get("id"), "name": name,
                      "summary": _snip(json.dumps(inp, sort_keys=True))}
                if name in SHELL_TOOLS and isinstance(inp, dict):
                    cmd = str(inp.get("command") or "")
                    ev["command"] = cmd
                    gate = gate_from_command(cmd)
                    if gate:
                        ev["kind"] = "gate"
                        ev["domain"], ev["op"] = gate
                if name in ASK_TOOLS:
                    ev["kind"] = "stall_ask"
                    ev["question"] = _snip(json.dumps(inp, sort_keys=True), 2000)
                out.append(ev)
        usage = msg.get("usage")
        if isinstance(usage, dict):
            out.append({
                "t": t, "kind": "usage",
                "input": int(usage.get("input_tokens") or 0),
                "output": int(usage.get("output_tokens") or 0),
                "cache_read": int(usage.get("cache_read_input_tokens") or 0),
                "cache_create": int(usage.get("cache_creation_input_tokens") or 0),
            })
    elif kind == "user":
        msg = d.get("message") or {}
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    out.append({
                        "t": t, "kind": "tool_result",
                        "tool_use_id": block.get("tool_use_id"),
                        "is_error": bool(block.get("is_error")),
                        "snippet": _snip(_result_text(block)),
                    })
    elif kind == "result":
        usage = d.get("usage") or {}
        out.append({
            "t": t, "kind": "result", "subtype": d.get("subtype"),
            "num_turns": d.get("num_turns"), "cost_usd": d.get("total_cost_usd"),
            "duration_ms": d.get("duration_ms"), "is_error": bool(d.get("is_error")),
            "session_id": d.get("session_id"), "text": _snip(d.get("result"), 1000),
            "usage": usage if isinstance(usage, dict) else {},
        })
    return out


def total_tokens(events: list[dict]) -> dict:
    """Sum of per-call usage — every token the model processed, which is
    what a token cap means (and what metered billing counts)."""
    tot = {"input": 0, "output": 0, "cache_read": 0, "cache_create": 0}
    for ev in events:
        if ev.get("kind") == "usage":
            for k in tot:
                tot[k] += int(ev.get(k) or 0)
    tot["total"] = sum(tot.values())
    return tot


def shell_summary(command: str) -> str:
    try:
        return _snip(" ".join(shlex.split(command)), 120)
    except ValueError:
        return _snip(command, 120)
