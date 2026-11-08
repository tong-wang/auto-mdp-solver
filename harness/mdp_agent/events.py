"""One event log for every brain.

The host's own stream is kept verbatim (``transcript.jsonl``); this module
reduces it to the events the launcher and ``report`` act on, so that a row
from one brain has the same columns as a row from another. Timestamps are
stamped on receipt — the streams carry none of their own.

Event kinds (all carry ``t``, seconds since launch):

    init         session_id, model, skills (the host's loaded skill names)
    text         assistant prose (snippet)
    tool_call    id, name, summary — plus ``command`` for shell calls
    gate         a tool_call that is ``python -m mdp_stage <dir> --for <op>``
    stall_ask    a tool_call that asks the human (the brain's ask tool)
    tool_result  tool_use_id, is_error, snippet
    usage        input, output, cache_read, cache_create (one API call)
    result       subtype, num_turns, cost_usd, duration_ms, is_error, text
    note         anything else worth keeping (host warnings, denials)

Two parsers: ``events_from_claude_line`` (Claude Code ``stream-json``) and
``events_from_codex_line`` (``codex exec --json``). Both verified against
captured streams on 2026-11-06 (Claude Code 2.1.319, codex-cli 0.159.0).
"""

from __future__ import annotations

import json
import re
import shlex

ASK_TOOLS = {"AskUserQuestion"}
SHELL_TOOLS = {"Bash"}
WEB_TOOLS = {"WebSearch", "WebFetch"}
# a shell command that reaches out: what the row's network_calls counts.
# Matched on the command prefix of each shell segment, never on URL text
# (a heredoc writing a README with a link in it is not a network call).
_NET_PROGRAMS = {"curl", "wget", "ssh", "scp", "sftp", "rsync"}
_NET_GIT = {"clone", "fetch", "pull", "push", "ls-remote", "submodule"}
_NET_INSTALLERS = {"pip", "pip3", "pipx", "uv", "npm", "npx", "pnpm", "yarn", "conda", "mamba",
                   "apt", "apt-get", "yum", "dnf", "brew", "cargo", "go"}
_NET_VERBS = {"install", "download", "add", "get", "sync", "update", "upgrade"}
_WRAPPERS = {"sudo", "nohup", "setsid", "time", "exec", "command", "env", "nice", "ionice",
             "stdbuf", "caffeinate", "timeout", "builtin",
             # shell keywords that precede a command inside a loop or a branch
             "do", "then", "else", "elif", "if", "while", "until", "{", "!"}
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(?P<tag>[A-Za-z_][A-Za-z0-9_]*)\1")
_SEGMENT = re.compile(r"\n|;|&&|\|\||\||&|\$\(|`|\(|\)")
_GATE = re.compile(r"-m\s+mdp_stage\s+(\S+)(?:.*?--for\s+(\w+))?")
SNIPPET = 200


_IGNORED_RE = re.compile(r"^\s*(?P<source>[^\n]+?):\s*`(?P<key>[^`]+)` is ignored", re.M)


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


def strip_heredocs(command: str) -> str:
    """The command with every here-document body removed: the body is file
    content, not something the shell runs."""
    lines = (command or "").split("\n")
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        tags = [m.group("tag") for m in _HEREDOC.finditer(line)]
        out.append(line)
        i += 1
        for tag in tags:
            while i < len(lines) and lines[i].strip() != tag:
                i += 1
            i += 1  # the terminator line itself
    return "\n".join(out)


def shell_segments(command: str) -> list[list[str]]:
    """Each simple command in ``command`` as its words, with leading
    variable assignments and wrappers (sudo, nohup, timeout N, …) dropped
    so the first word is the program."""
    segs = []
    for raw in _SEGMENT.split(strip_heredocs(command)):
        raw = raw.strip()
        if not raw:
            continue
        try:
            words = shlex.split(raw, posix=True)
        except ValueError:
            words = raw.split()
        while words:
            w = words[0]
            if _ASSIGN.match(w):
                words = words[1:]
            elif w in _WRAPPERS or w.rsplit("/", 1)[-1] in _WRAPPERS:
                words = words[1:]
                if w.rsplit("/", 1)[-1] in ("timeout", "nice", "ionice", "stdbuf") and words:
                    # their own option/argument before the program
                    while words and (words[0].startswith("-") or words[0][:1].isdigit()):
                        words = words[1:]
            else:
                break
        if words:
            segs.append(words)
    return segs


def is_network_command(command: str) -> bool:
    """True when a segment's program reaches out — curl/wget/ssh/scp/rsync,
    a git transfer, a package installer's fetching verb, or ``-m pip
    install`` under any interpreter. URL text alone never matches."""
    for words in shell_segments(command):
        prog = words[0].rsplit("/", 1)[-1]
        rest = words[1:]
        if prog in _NET_PROGRAMS:
            return True
        if prog == "git" and any(w in _NET_GIT for w in rest[:3]):
            return True
        if prog in _NET_INSTALLERS and any(w in _NET_VERBS for w in rest[:2]):
            return True
        for i, w in enumerate(words[:-2]):
            if w == "-m" and words[i + 1] in ("pip", "pip3", "uv") and words[i + 2] in _NET_VERBS:
                return True
    return False


_TRAIN_SCRIPT = re.compile(r"(^|/)[A-Za-z0-9_]+_train\.py$")
_REDIRECT = re.compile(r"^\d*[<>]")


def training_launches(events: list[dict]) -> list[str]:
    """Each launch of a ``{domain}_*_train.py`` script in the run's shell
    calls, as its normalized command (program and arguments, without the
    wrappers and redirections around it): the list the relaunch count
    reads. A script launched twice with the same arguments — after a host
    time limit killed it, or after a fix — appears twice; a shell loop that
    launches several seeds (``for s in 1 2 3; do … --seed $s … & done``)
    appears once, with the variable unexpanded."""
    launches = []
    for ev in events:
        if ev.get("kind") not in ("tool_call", "gate") or "command" not in ev:
            continue
        for words in shell_segments(ev["command"]):
            idx = next((i for i, w in enumerate(words) if _TRAIN_SCRIPT.search(w)), None)
            if idx is None or idx > 2:
                continue
            if idx and any(not w.startswith(("-", "$")) and "python" not in w for w in words[:idx]):
                continue  # the script is an argument of something else (rg, sed, cat)
            # the word after a redirection operator is its file, not an argument
            kept, skip = [], False
            for w in words[idx:]:
                if skip:
                    skip = False
                    continue
                if _REDIRECT.match(w):
                    skip = w in (">", ">>", "<", "2>", "&>", "1>") or w.endswith((">", "<"))
                    continue
                kept.append(w)
            launches.append(" ".join(kept))
    return launches


def relaunch_count(events: list[dict]) -> int:
    """Launches of a training command whose normalized form already ran."""
    launches = training_launches(events)
    return len(launches) - len(set(launches))


STAGE_TABLE = "table"


def gate_from_command(command: str) -> tuple[str, str] | None:
    """``(domain_arg, op)`` when the command runs the stage gate, else None;
    ``op`` is ``"table"`` for the bare stage table (``mdp_stage <dir>`` with
    no ``--for``), which reports where the folder stands and opens no op."""
    m = _GATE.search(command)
    if not m:
        return None
    return m.group(1), m.group(2) or STAGE_TABLE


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
                    "model": d.get("model"),
                    "skills": [s for s in (d.get("skills") or []) if isinstance(s, str)],
                    "permission_mode": d.get("permissionMode"),
                    "plugins": [
                        f"{p.get('name')}@{p.get('version')}"
                        for p in (d.get("plugins") or []) if isinstance(p, dict)
                    ]})
    elif kind == "system" and d.get("subtype") == "compact_boundary":
        # the host compacted the conversation (--autocompact): what it held
        # before and after, and how much it has dropped so far
        m = d.get("compact_metadata") or {}
        out.append({"t": t, "kind": "compaction", "trigger": m.get("trigger"),
                    "pre_tokens": m.get("pre_tokens"), "post_tokens": m.get("post_tokens"),
                    "dropped_total": m.get("cumulative_dropped_tokens"),
                    "duration_ms": m.get("duration_ms")})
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
                    if is_network_command(cmd):
                        ev["network"] = True
                if name in WEB_TOOLS:
                    ev["network"] = True
                    ev["web"] = True
                    ev["target"] = str(inp.get("url") or inp.get("query") or "") if isinstance(inp, dict) else ""
                if name in ASK_TOOLS:
                    ev["kind"] = "stall_ask"
                    ev["question"] = _snip(json.dumps(inp, sort_keys=True), 2000)
                out.append(ev)
        usage = msg.get("usage")
        if isinstance(usage, dict):
            # one assistant line per content block, each carrying the whole
            # message's usage under the same message id — count it once
            out.append({
                "t": t, "kind": "usage", "message_id": msg.get("id"),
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
        denials = d.get("permission_denials") or []
        out.append({
            "t": t, "kind": "result", "subtype": d.get("subtype"),
            "num_turns": d.get("num_turns"), "cost_usd": d.get("total_cost_usd"),
            "duration_ms": d.get("duration_ms"), "is_error": bool(d.get("is_error")),
            "session_id": d.get("session_id"), "text": _snip(d.get("result"), 1000),
            "usage": usage if isinstance(usage, dict) else {},
            "terminal_reason": d.get("terminal_reason"),
            "permission_denials": len(denials) if isinstance(denials, list) else None,
        })
        if denials:
            out.append({"t": t, "kind": "note", "note": "permission_denials",
                        "detail": _snip(json.dumps(denials), 1000)})
    return out


def events_from_codex_line(line: str, t: float) -> list[dict]:
    """Normalize one line of ``codex exec --json``. Shapes seen 2026-11-06:
    ``thread.started`` · ``turn.started`` · ``item.started/completed`` with
    item types ``agent_message`` / ``command_execution`` (command,
    aggregated_output, exit_code, status) / ``error`` · ``turn.completed``
    with ``usage`` (input_tokens, cached_input_tokens,
    cache_write_input_tokens, output_tokens, reasoning_output_tokens). A
    failed turn is reported as ``turn.failed``. Codex has no ask tool: a
    question is prose, so the stall file is the only stall signal."""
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
    if kind == "thread.started":
        out.append({"t": t, "kind": "init", "session_id": d.get("thread_id"),
                    "model": None, "skills": [], "permission_mode": None, "plugins": []})
    elif kind in ("item.started", "item.completed"):
        item = d.get("item") or {}
        itype = item.get("type")
        if itype == "agent_message" and kind == "item.completed":
            # the full text rides along: Codex's result event carries no
            # text, so the brain's last message is its final report
            out.append({"t": t, "kind": "text", "snippet": _snip(item.get("text")),
                        "text": str(item.get("text") or "")})
        elif itype == "command_execution":
            if kind == "item.started":
                cmd = str(item.get("command") or "")
                ev = {"t": t, "kind": "tool_call", "id": item.get("id"), "name": "shell",
                      "summary": _snip(cmd), "command": cmd}
                gate = gate_from_command(cmd)
                if gate:
                    ev["kind"] = "gate"
                    ev["domain"], ev["op"] = gate
                if is_network_command(cmd):
                    ev["network"] = True
                out.append(ev)
            else:
                code = item.get("exit_code")
                out.append({"t": t, "kind": "tool_result", "tool_use_id": item.get("id"),
                            "is_error": bool(code not in (0, None)),
                            "snippet": _snip(item.get("aggregated_output"))})
        elif itype == "error" and kind == "item.completed":
            msg = str(item.get("message") or "")
            ev = {"t": t, "kind": "note", "note": "host_error", "detail": _snip(msg, 500)}
            ignored = [{"source": m.group("source").strip(), "key": m.group("key")}
                       for m in _IGNORED_RE.finditer(msg)]
            if ignored:
                # "Codex is ignoring N unrecognized configuration settings …
                # <source>: `<key>` is ignored" — keys a config SOURCE set that
                # this Codex does not know. The source names whose settings
                # were dropped: the smoke run's three were the account's
                # managed-requirements bundle, not the launcher's -c flags
                # (its rollout shows effort/approval/sandbox as passed).
                ev.update({"note": "config_ignored", "ignored": ignored})
            out.append(ev)
    elif kind == "turn.completed":
        u = d.get("usage") or {}
        if isinstance(u, dict):
            out.append({
                "t": t, "kind": "usage",
                "input": int(u.get("input_tokens") or 0) - int(u.get("cached_input_tokens") or 0),
                "output": int(u.get("output_tokens") or 0),
                "cache_read": int(u.get("cached_input_tokens") or 0),
                "cache_create": int(u.get("cache_write_input_tokens") or 0),
            })
        out.append({"t": t, "kind": "result", "subtype": "success", "num_turns": None,
                    "cost_usd": None, "duration_ms": None, "is_error": False,
                    "session_id": None, "text": "", "usage": u if isinstance(u, dict) else {},
                    "terminal_reason": "turn.completed", "permission_denials": None})
    elif kind == "turn.failed":
        err = d.get("error") or {}
        out.append({"t": t, "kind": "result", "subtype": "error_turn_failed",
                    "num_turns": None, "cost_usd": None, "duration_ms": None,
                    "is_error": True, "session_id": None,
                    "text": _snip(err.get("message") if isinstance(err, dict) else err, 1000),
                    "usage": {}, "terminal_reason": "turn.failed", "permission_denials": None})
    return out


def total_tokens(events: list[dict]) -> dict:
    """Sum of per-call usage. ``fresh`` = input + output + cache_create —
    the work the model did on new material, which is what ``caps.tokens``
    bounds; ``cache_read`` is the context re-read on every call (a brain at
    high effort re-reads ~190k cached tokens per call: the spec and the
    exemplars) and is reported beside it, bounded by its own cap.
    ``total`` is everything processed."""
    tot = {"input": 0, "output": 0, "cache_read": 0, "cache_create": 0, "calls": 0}
    seen: set = set()
    for ev in events:
        if ev.get("kind") == "usage":
            mid = ev.get("message_id")
            if mid:
                if mid in seen:
                    continue
                seen.add(mid)
            tot["calls"] += 1
            for k in ("input", "output", "cache_read", "cache_create"):
                tot[k] += int(ev.get(k) or 0)
    tot["fresh"] = tot["input"] + tot["output"] + tot["cache_create"]
    tot["total"] = tot["fresh"] + tot["cache_read"]
    return tot


def cache_read_profile(events: list[dict]) -> dict:
    """The per-call cache-read sequence, summarized: how much context the
    brain re-reads on each call and how fast that grows. ``slope`` is the
    least-squares tokens-per-call over the call index — the figure a
    context rule or a compaction window is meant to bend. Codex reports
    usage once per turn, so its profile is one point and the slope None."""
    seq: list[int] = []
    seen: set = set()
    for ev in events:
        if ev.get("kind") != "usage":
            continue
        mid = ev.get("message_id")
        if mid:
            if mid in seen:
                continue
            seen.add(mid)
        seq.append(int(ev.get("cache_read") or 0))
    n = len(seq)
    if n == 0:
        return {"calls": 0, "first": None, "last": None, "max": None, "mean": None, "slope": None}
    slope = None
    if n >= 2:
        xm = (n - 1) / 2
        ym = sum(seq) / n
        sxx = sum((i - xm) ** 2 for i in range(n))
        slope = round(sum((i - xm) * (y - ym) for i, y in enumerate(seq)) / sxx, 1)
    return {"calls": n, "first": seq[0], "last": seq[-1], "max": max(seq),
            "mean": round(sum(seq) / n), "slope": slope}


def host_total_tokens(events: list[dict]) -> dict | None:
    """The host's own session total, in the same keys as ``total_tokens``:
    the authoritative figure for a run that ended on its own, and the
    cross-check for the per-call sum. Summed over EVERY result event —
    a Claude run that ends its turn to wait for a background job gets a
    result event per turn, each carrying that turn's usage alone (the
    lean secretary run: 22 of them; the last held 4.6 M of 27.9 M)."""
    results = [e for e in events if e.get("kind") == "result" and e.get("usage")]
    if not results:
        return None
    tot = {"input": 0, "output": 0, "cache_read": 0, "cache_create": 0}
    seen = False
    for r in results:
        u = r.get("usage") or {}
        if "input_tokens" in u and "cache_read_input_tokens" in u:      # Claude
            part = {"input": u.get("input_tokens"), "output": u.get("output_tokens"),
                    "cache_read": u.get("cache_read_input_tokens"),
                    "cache_create": u.get("cache_creation_input_tokens")}
        elif "input_tokens" in u:                                         # Codex
            part = {"input": int(u.get("input_tokens") or 0) - int(u.get("cached_input_tokens") or 0),
                    "output": u.get("output_tokens"),
                    "cache_read": u.get("cached_input_tokens"),
                    "cache_create": u.get("cache_write_input_tokens")}
        else:
            continue
        seen = True
        for k in tot:
            tot[k] += int(part.get(k) or 0)
    if not seen:
        return None
    tot["fresh"] = tot["input"] + tot["output"] + tot["cache_create"]
    tot["total"] = tot["fresh"] + tot["cache_read"]
    return tot


def estimate_cost_usd(tokens: dict, rates: dict | None) -> float | None:
    """USD from ``rates`` (per million tokens: input, output, cache_read,
    cache_create), for a run the host killed before reporting a cost. None
    without rates — never a number from a remembered price list."""
    if not rates:
        return None
    try:
        return round(sum(
            tokens.get(k, 0) * float(rates.get(k, 0)) for k in
            ("input", "output", "cache_read", "cache_create")
        ) / 1e6, 4)
    except (TypeError, ValueError):
        return None


def shell_summary(command: str) -> str:
    try:
        return _snip(" ".join(shlex.split(command)), 120)
    except ValueError:
        return _snip(command, 120)
