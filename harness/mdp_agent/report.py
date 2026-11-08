"""``report``: one TSV row per run folder, from the three layers the run
leaves behind — the manifest and the normalized event log (the launcher's
own, trusted), and the pipeline's records in the domain folder (the run
plan, the results tree, the wrapper). Aggregation across runs is the
caller's job; this module only makes the rows comparable."""

from __future__ import annotations

import json
from pathlib import Path

from mdp_agent.bundle import STALL_FILE
from mdp_agent.events import cache_read_profile, relaunch_count
from mdp_agent.run import EVENTS, MANIFEST, STALL_JSON, WEB_FORBIDDEN

OPS = ("build", "solve", "escalate", "interpret", "package")

COLUMNS = [
    "run_id", "name", "variant", "host", "model", "effort_reported", "plugin_version", "containerized",
    "status", "exit_code", "reason", "wall_s", "turns", "turn_ends", "relaunches", "tool_calls", "shell_calls",
    "gate_calls", "failed_tool_calls", "network_calls", "web_calls", "web_in_solve",
    *[f"t_{op}" for op in OPS],
    "tokens_fresh", "tokens_in", "tokens_out", "tokens_cache_read", "tokens_cache_create",
    "model_calls", "cache_read_max", "cache_read_mean", "cache_read_slope",
    "lean_reading", "autocompact", "compactions", "cost_usd", "cost_source", "runplan_target", "result_runs",
    "policy_file", "stall",
]


def _load_events(run_dir: Path) -> list[dict]:
    p = run_dir / EVENTS
    if not p.is_file():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4g}" if abs(v) < 1 else f"{v:.1f}"
    s = str(v).replace("\t", " ").replace("\n", " ")
    return s


def row_for(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / MANIFEST).read_text())
    events = _load_events(run_dir)
    name = manifest.get("name", "")
    domain = run_dir / name
    brain = manifest.get("brain") or {}
    # the host's session total when it exists (a run that ended on its own),
    # else the launcher's per-call sum
    tokens = manifest.get("tokens_host") or manifest.get("tokens") or {}
    tokens = {**(manifest.get("tokens") or {}), **tokens}
    calls = [e for e in events if e.get("kind") in ("tool_call", "gate", "stall_ask")]
    gates = [e for e in events if e.get("kind") == "gate" and e.get("op") not in (None, "table")]
    first_gate = {}
    for g in gates:
        first_gate.setdefault(g["op"], g["t"])
    failed = sum(1 for e in events if e.get("kind") == "tool_result" and e.get("is_error"))
    results = [e for e in events if e.get("kind") == "result"]
    profile = manifest.get("cache_profile") or cache_read_profile(events)
    context = manifest.get("context") or {}

    runplan = domain / f"{name}.runplan.json"
    target = None
    if runplan.is_file():
        try:
            target = json.loads(runplan.read_text()).get("target")
        except ValueError:
            target = None
    result_runs = None
    if target and (domain / "results" / str(target)).is_dir():
        # the gate's rl.artifacts rule: a run dir holds a model and an eval
        # TSV; figure/probe/tensorboard folders beside them are not runs
        result_runs = sum(
            1 for d in (domain / "results" / str(target)).iterdir()
            if d.is_dir() and d.name != "benchmark"
            and any(d.glob("*.zip")) and any(d.glob("*.tsv"))
        )
    stall = ""
    if (run_dir / STALL_JSON).is_file():
        stall = json.loads((run_dir / STALL_JSON).read_text()).get("question", "")
    elif (domain / STALL_FILE).is_file():
        stall = (domain / STALL_FILE).read_text()
    stall = " ".join(stall.split())[:160]

    row = {
        "run_id": manifest.get("run_id"), "name": name,
        "variant": manifest.get("variant"), "host": brain.get("host"),
        "model": manifest.get("model_reported") or brain.get("model"),
        "effort_reported": manifest.get("effort_reported") or manifest.get("effort_source") or None,
        "plugin_version": brain.get("plugin_version"),
        "containerized": (manifest.get("containerized") or {}).get("inside"),
        "status": manifest.get("status"), "exit_code": manifest.get("exit_code"),
        "reason": manifest.get("reason"), "wall_s": manifest.get("elapsed_s"),
        "turns": manifest.get("num_turns") or (sum(int(r.get("num_turns") or 0) for r in results) or None),
        "turn_ends": manifest.get("turn_ends", len(results)),
        "relaunches": manifest.get("relaunches", relaunch_count(events)),
        "tool_calls": len(calls),
        "shell_calls": sum(1 for e in calls if "command" in e),
        "gate_calls": len(gates), "failed_tool_calls": failed,
        "network_calls": sum(1 for e in events if e.get("network") and not e.get("web")),
        "web_calls": sum(1 for e in events if e.get("web")),
        "web_in_solve": sum(1 for e in events if e.get("web") and e.get("stage") in WEB_FORBIDDEN),
        **{f"t_{op}": (round(first_gate[op], 1) if op in first_gate else None) for op in OPS},
        "tokens_fresh": tokens.get("fresh"),
        "tokens_in": tokens.get("input"), "tokens_out": tokens.get("output"),
        "tokens_cache_read": tokens.get("cache_read"),
        "tokens_cache_create": tokens.get("cache_create"),
        "model_calls": tokens.get("calls"),
        "cache_read_max": profile.get("max"), "cache_read_mean": profile.get("mean"),
        "cache_read_slope": profile.get("slope"),
        "lean_reading": context.get("lean_reading", False),
        "autocompact": context.get("autocompact_tokens"),
        "compactions": len(manifest.get("compactions") or [e for e in events if e.get("kind") == "compaction"]),
        "cost_usd": manifest.get("cost_usd"),
        "cost_source": manifest.get("cost_source") or ("host" if manifest.get("cost_usd") is not None else "none"),
        "runplan_target": target,
        "result_runs": result_runs,
        "policy_file": (domain / f"{name}_policy.py").is_file(),
        "stall": stall,
    }
    return row


def tsv(rows: list[dict]) -> str:
    lines = ["\t".join(COLUMNS)]
    for r in rows:
        lines.append("\t".join(_fmt(r.get(c)) for c in COLUMNS))
    return "\n".join(lines) + "\n"
