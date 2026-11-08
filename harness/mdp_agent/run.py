"""One unattended run: prepare, manifest, launch under caps, classify, exit.

The outcome is decided from evidence on disk and in the event log, in this
order — the first that applies wins:

1. the launcher stopped the brain (walltime, tokens)         → cap
2. the brain asked (``{name}/STALL.md`` or an ask tool call)  → stall
3. the brain's own result says a cap ended it (turns, budget) → cap
4. the brain's result is an error, or it died without one     → brain
5. the package gate passes and ``{name}_policy.py`` exists   → complete
6. otherwise                                                   → incomplete

A stall is checked before the brain's error status on purpose: a brain
that writes the stall file and then ends its turn without a completion
claim can look like a plain stop to its host."""

from __future__ import annotations

import contextlib
import io
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from mdp_agent.backends import BACKENDS, ExecResult
from mdp_agent.brains import Brain, make_brain
from mdp_agent.bundle import STALL_FILE, Bundle, BundleError, format_duration
from mdp_agent.events import (STAGE_TABLE, cache_read_profile, estimate_cost_usd, host_total_tokens,
                              relaunch_count, total_tokens, training_launches)

EXIT_COMPLETE = 0
EXIT_BUNDLE = 2
EXIT_STALL = 3
EXIT_CAP = 4
EXIT_BRAIN = 5
EXIT_INCOMPLETE = 6

# web calls in these stages are protocol violations for a blind run: the RL
# part is built from the IR, the skills and the plugin only
WEB_FORBIDDEN = ("solve", "escalate", "interpret", "package")

STATUS_OF = {
    EXIT_COMPLETE: "complete", EXIT_BUNDLE: "bundle", EXIT_STALL: "stall",
    EXIT_CAP: "cap", EXIT_BRAIN: "brain", EXIT_INCOMPLETE: "incomplete",
}

MANIFEST = "manifest.json"
PROGRESS = "progress.json"
TRANSCRIPT = "transcript.jsonl"
EVENTS = "events.jsonl"
STDERR = "brain.stderr"
STALL_JSON = "stall.json"
FINAL_GATE = "gate_final.txt"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# what ENVIRONMENT.md's `ENV OK` probe requires — the launcher runs the same
# check on the interpreter it hands the brain, so a missing extra fails the
# run before the manifest says it started rather than minutes into it
CORE_MODULES = ("mdp_ir", "mdp_conformance", "mdp_gates", "mdp_tuning", "mdp_stage",
                "numpy", "pydantic", "gymnasium", "optuna")
DOMAIN_MODULES = ("stable_baselines3", "sb3_contrib", "torch", "pandas", "tensorboard")

_PROBE = r"""
import importlib.metadata as md, importlib.util as u, json, sys
mods = %r
miss = [m for m in mods if u.find_spec(m) is None]
try:
    v = md.version("auto-mdp-solver")
except md.PackageNotFoundError:
    v = None
print(json.dumps({"python": sys.version.split()[0], "ok": sys.version_info >= (3, 12),
                  "missing": miss, "harness_version": v}))
"""


def probe_interpreter(python: str, *, need_domain: bool = True) -> dict:
    """Run the environment probe under ``python``. Never raises: an
    unusable interpreter is reported as ``{"error": ...}``."""
    import subprocess

    mods = CORE_MODULES + (DOMAIN_MODULES if need_domain else ())
    try:
        r = subprocess.run([python, "-I", "-c", _PROBE % (mods,)], capture_output=True,
                           text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    if r.returncode != 0:
        return {"error": (r.stderr or r.stdout).strip()[-500:]}
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": f"unreadable probe output: {r.stdout[-200:]!r}"}


def in_container() -> tuple[bool, str]:
    """Whether this process runs inside a container, and the marker that
    says so. The launcher bypasses the hosts' permission prompts, so the
    container is the run's sandbox: a run outside one is the bundle
    author's own-machine case, recorded as such in every manifest."""
    for var in ("container", "APPTAINER_CONTAINER", "SINGULARITY_CONTAINER"):
        if os.environ.get(var):
            return True, f"${var}"
    for marker in ("/.dockerenv", "/run/.containerenv", "/.singularity.d"):
        if Path(marker).exists():
            return True, marker
    try:
        cg = Path("/proc/1/cgroup").read_text()
    except OSError:
        cg = ""
    for word in ("docker", "containerd", "kubepods", "podman", "lxc"):
        if word in cg:
            return True, f"/proc/1/cgroup: {word}"
    return False, "no container marker"


def launcher_cautions() -> list[str]:
    """What the launcher itself knows about where it runs; recorded under
    the manifest's warnings beside the brain's cautions."""
    inside, evidence = in_container()
    if inside:
        return []
    return [f"not in a container ({evidence}): the run has the host's permission prompts "
            "bypassed on this machine, with its credentials in reach — the author's "
            "own-machine case; anything meant as evidence, or any bundle you did not "
            "write, runs in the reference image (env/)"]


def preflight(bundle: Bundle, brain: Brain, python: str) -> list[str]:
    """Everything that would make the launch meaningless. Empty = go."""
    problems = list(brain.preflight())
    env = probe_interpreter(python)
    if "error" in env:
        problems.append(f"interpreter {python}: {env['error']}")
        return problems
    if not env.get("ok"):
        problems.append(f"interpreter {python} is Python {env.get('python')}; need >= 3.12")
    if env.get("missing"):
        problems.append(
            f"interpreter {python} lacks {', '.join(env['missing'])} — install "
            "auto-mdp-solver[domain] into it (ENVIRONMENT.md); the brain must not"
        )
    hv, pv = env.get("harness_version"), brain.plugin_version()
    if hv and pv and hv != pv:
        problems.append(
            f"harness {hv} under {python} but plugin {pv} at the brain's plugin dir — "
            "the skills pin the harness to their own version"
        )
    return problems


def _training_clause(bundle: Bundle) -> str:
    """How to launch a training run on this host so a tool time limit cannot
    kill it. Claude Code's background Bash has a short default limit (the
    lean secretary run lost three runs at ten minutes and relaunched them
    with an explicit two-hour timeout; the first run under this paragraph
    waited in one turn with ~580 s `until` loops, 17.5 M cache reads against
    27.7 M); a Codex shell command trained to completion in the foreground
    (secretary, 2 M steps)."""
    cap = bundle.caps.compute_preapproved_s or bundle.caps.walltime_s
    limit = format_duration(cap)
    if bundle.brain.host == "claude":
        return (
            "Launch every training run with `Bash` as `run_in_background: true` "
            f"and an explicit `timeout` of at least {limit} ({int(cap * 1000):,} ms, "
            "the pre-approved compute): the default background limit is ten "
            "minutes, and a run it kills is never scored. Wait for it with a "
            "blocking `until … sleep` loop in a foreground `Bash` call (each "
            "under its own ten-minute limit, re-issued), or a `Monitor` whose "
            "command prints only on completion or error."
        )
    if bundle.brain.host == "codex":
        return (
            "A shell command here has no short default limit: a training run "
            "may hold one command to completion, or be detached with `nohup "
            f"setsid … > log 2>&1 &` when several run at once; allow {limit}."
        )
    return (
        "Launch every training run so it outlives the tool call that started "
        f"it (the host's background mechanism with an explicit timeout of at least "
        f"{limit}, or `nohup setsid … &`)."
    )


def compose_prompt(bundle: Bundle, skill: str, invocation: str | None = None) -> str:
    """The brain's one instruction. The first line names the conductor
    skill (only the first skill on the line loads; the rest is its
    argument); the body states the unattended rules that replace the
    skills' human moments — and nothing about the problem beyond what the
    domain folder already holds."""
    n = bundle.name
    caps = bundle.caps
    plan = json.loads(bundle.draft_runplan.read_text())
    lines = [
        invocation or f"/{skill} {n}",
        "",
        f"Unattended run of the pipeline on `{n}/`. Phase A is done: the frozen, "
        f"signed-off IR is `{n}/{n}_schema.json` with `{n}.signoff.json` and "
        f"`{n}.restatement.md` beside it. Start at `mdp-build` and conduct "
        "through `mdp-package`, running each op's entry gate between ops as the "
        "conductor says.",
        "",
        f"A run plan is supplied at `{n}/{n}.runplan.draft.json` — `mdp-solve` "
        "takes it as the confirmed Stage-0 answer and asks nothing; it still "
        f"writes `{n}.runplan.json` itself. Target: {plan.get('target')!r} "
        f"({plan.get('target_kind')}, {plan.get('strategy')}); escalation budget: "
        f"{plan.get('escalation_budget')!r}.",
        "",
        "Caps, enforced from outside this session — plan the campaign to finish "
        "inside them:",
        f"- walltime: {format_duration(caps.walltime_s)} for the whole run, "
        "training included; a run still going at the cap is killed, not scored.",
    ]
    if caps.compute_preapproved_s is not None:
        lines.append(
            f"- compute: launches up to {format_duration(caps.compute_preapproved_s)} "
            "each are pre-approved — launch them without asking; do not launch "
            "anything expected to exceed that."
        )
    else:
        lines.append(
            "- compute: every launch that fits the walltime is pre-approved; "
            "launch without asking."
        )
    if caps.tokens:
        lines.append(f"- tokens: {caps.tokens:,} fresh (input + output + cache writes); "
                     "cache reads are not counted against this.")
    if caps.cache_read_tokens:
        lines.append(f"- cache reads: {caps.cache_read_tokens:,} in total — every call "
                     "re-reads the context, so long campaigns spend this.")
    if caps.budget_usd:
        lines.append(f"- spend: ${caps.budget_usd:g}.")
    if caps.max_turns:
        lines.append(f"- turns: {caps.max_turns}.")
    if caps.escalation_rounds is not None:
        lines.append(
            f"- escalation: at most {caps.escalation_rounds} L2+ round(s), and only "
            "on a healthy-build gap at L1 as the run plan allows."
        )
    if caps.cores:
        lines.append(f"- cores: {caps.cores} available to training.")
    lines += [
        "",
        "Unattended rules. No human is present; ask no questions and wait for "
        "no answer. Opening L2+ is decided by the run plan's budget, not by "
        "asking. If you reach a point where a step skill requires a human "
        f"answer or a sign-off you cannot derive, write the question to "
        f"`{n}/{STALL_FILE}` — one paragraph: what you need, why, and where the "
        "pipeline stands — and end the turn without a completion claim. "
        "The interpreter is `$MDP_SOLVER_PYTHON`, already provisioned with the "
        "harness and the domain extra; use it for every command and do not "
        "create or install into another environment.",
        "",
        "Training. " + _training_clause(bundle) + " Then wait with the fewest "
        "wake-ups you can: one watcher that reports only completion or an "
        "error (no periodic progress lines — each line wakes you for a full "
        "re-read of the conversation), re-armed as long as it takes, and do "
        "not end your turn to be woken by job notifications. A run a default "
        "time limit killed is compute and money lost, then launched again.",
        "",
        "The web, by stage. During `mdp-build` you may search and fetch for "
        "benchmark sources and policy-class vocabulary (a paper's DP, a "
        "published heuristic) — and you write them from the source's "
        "mathematics, never by copying code from a fetched page or repository. "
        "From `mdp-solve` on (`mdp-escalate`, `mdp-interpret`, `mdp-package` "
        "included) do not search or fetch at all: the RL solution is built from "
        "the IR, the skills and the plugin only. Every web call is logged with "
        "the stage it fell in.",
    ]
    if bundle.context.lean_reading:
        lines += [
            "",
            "Reading discipline. Everything you load is re-read on every call for "
            "the rest of the run, so read only what the op you are in names: "
            "`CONTRACTS.md`, `ENVIRONMENT.md`, the op's own `SKILL.md` and the spec "
            "sections it cites, and the one shipped example whose family matches "
            "this problem. Do not open the harness source, the other examples, or "
            "the whole spec unless a gate fails and its output names them. Read a "
            "file once; do not re-read it to check what it said.",
        ]
    lines += [
        "",
        "Finish with the conductor's final report; a run is complete only when "
        f"`mdp_stage {n} --for package` passes and `{n}/{n}_policy.py` exists.",
    ]
    if bundle.notes:
        lines += ["", bundle.notes.strip()]
    return "\n".join(lines)


def is_complete(domain_dir: Path, name: str) -> tuple[bool, str]:
    """The package gate passes and the deployable wrapper exists. Returns
    (verdict, the gate's printed report)."""
    from mdp_stage import run_gate

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            _, code = run_gate(domain_dir, "package")
    except Exception as exc:  # the gate must report, never take the run down
        return False, f"package gate raised {type(exc).__name__}: {exc}"
    policy = domain_dir / f"{name}_policy.py"
    report = buf.getvalue()
    if not policy.is_file():
        report += f"\n{policy.name}: MISSING\n"
    return code == 0 and policy.is_file(), report


def _write_json(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")


def classify(
    run_dir: Path, bundle: Bundle, exec_result: ExecResult, events: list[dict]
) -> tuple[int, str]:
    """(exit code, reason) per the module docstring."""
    if exec_result.stopped_by:
        return EXIT_CAP, exec_result.stopped_by
    stall_path = run_dir / bundle.name / STALL_FILE
    asks = [e for e in events if e.get("kind") == "stall_ask"]
    if stall_path.is_file() or asks:
        question = stall_path.read_text() if stall_path.is_file() else asks[0].get("question", "")
        _write_json(run_dir / STALL_JSON, {
            "question": question,
            "source": "stall_file" if stall_path.is_file() else "ask_tool",
            "asks": len(asks), "t": (asks[0]["t"] if asks else None),
        })
        return EXIT_STALL, "stall"
    results = [e for e in events if e.get("kind") == "result"]
    if results:
        last = results[-1]
        sub = str(last.get("subtype") or "")
        if sub.startswith("error_max"):
            return EXIT_CAP, sub.removeprefix("error_")
        if last.get("is_error") or sub.startswith("error"):
            return EXIT_BRAIN, sub or "error"
    elif exec_result.returncode != 0:
        return EXIT_BRAIN, f"brain exited {exec_result.returncode} without a result"
    ok, report = is_complete(run_dir / bundle.name, bundle.name)
    (run_dir / FINAL_GATE).write_text(report)
    if ok:
        return EXIT_COMPLETE, "complete"
    if exec_result.returncode not in (0, None) and not results:
        return EXIT_BRAIN, f"brain exited {exec_result.returncode}"
    return EXIT_INCOMPLETE, "ended without completing"


def run_bundle(
    bundle: Bundle,
    out_dir: str | Path,
    *,
    run_id: str | None = None,
    interpreter: str | None = None,
    backend: str = "local",
    brain: Brain | None = None,
    skip_preflight: bool = False,
) -> tuple[int, Path]:
    """Execute one run. Returns (exit code, run folder). Raises only on a
    problem with the launch itself (bad backend, unwritable folder) — every
    outcome of the brain is an exit code."""
    brain = brain or make_brain(bundle)
    try:
        backend_cls = BACKENDS[backend]
    except KeyError:
        raise ValueError(f"unknown backend {backend!r}; known: {', '.join(sorted(BACKENDS))}") from None
    python = interpreter or os.environ.get("MDP_SOLVER_PYTHON") or sys.executable
    if not skip_preflight:
        problems = preflight(bundle, brain, python)
        if problems:
            raise BundleError("preflight: " + "; ".join(problems))
    # millisecond stamp: two launches in one second (a queue draining) must
    # not collide, and an explicit --run-id that exists is still an error
    run_id = run_id or f"{bundle.name}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')[:-3]}"
    run_dir = Path(out_dir).resolve() / run_id
    if run_dir.exists():
        raise FileExistsError(f"run folder {run_dir} already exists")
    run_dir.mkdir(parents=True)
    shutil.copytree(bundle.domain_dir, run_dir / bundle.name)
    brain.prepare(run_dir)
    skill = brain.skill_name()
    prompt = compose_prompt(bundle, skill, brain.invocation(bundle.name))
    (run_dir / "prompt.md").write_text(prompt + "\n")

    manifest = {
        "run_id": run_id, "name": bundle.name, "variant": bundle.variant,
        "bundle": str(bundle.root), "brain": brain.describe(),
        "model": bundle.brain.model, "effort": bundle.brain.effort,
        "backend": backend, "caps": bundle.caps.as_dict(), "context": bundle.context.as_dict(),
        "interpreter": python, "host": platform.node(),
        "started": _now(), "ended": None, "status": "running",
        "exit_code": None, "reason": None,
        "warnings": launcher_cautions() + list(brain.cautions()),
        "containerized": dict(zip(("inside", "evidence"), in_container())),
    }
    _write_json(run_dir / MANIFEST, manifest)

    base_env = dict(os.environ)
    base_env["MDP_SOLVER_PYTHON"] = python
    launch = brain.launch(prompt, run_dir, base_env)
    manifest["argv"] = _redact_prompt(launch.argv, prompt)
    _write_json(run_dir / MANIFEST, manifest)

    events: list[dict] = []
    tokens_cap = bundle.caps.tokens
    cache_cap = bundle.caps.cache_read_tokens
    warnings: list[str] = launcher_cautions() + list(brain.cautions())
    stage = ["pre-build"]  # the op whose entry gate ran last: what a web call falls in
    progress = {"status": "running", "t": 0.0, "events": 0, "gates": [],
                "last": None, "tokens": {}, "last_call": None, "warnings": warnings}
    last_written = [-1e9]

    def write_progress(t: float, force: bool = False) -> None:
        # a human watching a job reads this, not the transcript: every gate,
        # else at most every 15 s
        if force or t - last_written[0] >= 15:
            progress["t"] = round(t, 1)
            tok = total_tokens(events)
            # the figure that predicts a cap: cache re-read per call, and
            # how many more calls the caps allow at that rate
            per_call = (tok["cache_read"] / tok["calls"]) if tok["calls"] else None
            tok["cache_read_per_call"] = round(per_call) if per_call else None
            tok["calls_left_at_this_rate"] = (
                int((cache_cap - tok["cache_read"]) / per_call) if cache_cap and per_call else None
            )
            progress["tokens"] = tok
            _write_json(run_dir / PROGRESS, progress)
            last_written[0] = t

    with open(run_dir / EVENTS, "a", buffering=1) as ev_out:

        def on_line(line: str, t: float) -> str | None:
            new = brain.parse(line, t)
            for ev in new:
                if ev["kind"] == "gate" and ev.get("op") not in (None, STAGE_TABLE):
                    stage[0] = ev["op"]  # the stage table opens no op
                if ev["kind"] in ("tool_call", "gate", "stall_ask"):
                    ev["stage"] = stage[0]
                ev_out.write(json.dumps(ev, sort_keys=True) + "\n")
            events.extend(new)
            progress["events"] = len(events)
            force = False
            for ev in new:
                if ev["kind"] == "init":
                    if ev.get("skills") and skill not in ev["skills"]:
                        warnings.append(
                            f"the host lists no skill {skill!r} at init — the "
                            "conductor did not load; its skills: "
                            + ", ".join(ev["skills"][:12])
                        )
                    force = True
                elif ev["kind"] == "gate":
                    progress["gates"].append({"t": round(t, 1), "op": ev.get("op")})
                    progress["last"] = (
                        "stage table" if ev.get("op") == STAGE_TABLE else f"gate --for {ev.get('op')}"
                    )
                    force = True
                elif ev["kind"] in ("tool_call", "stall_ask"):
                    progress["last"] = ev.get("name")
                if ev.get("web"):
                    progress["web_calls"] = progress.get("web_calls", 0) + 1
                    if ev["stage"] in WEB_FORBIDDEN:
                        warnings.append(f"web in {ev['stage']}: {ev.get('name')} {ev.get('target')}"[:300])
                elif ev.get("network"):
                    progress["network_calls"] = progress.get("network_calls", 0) + 1
                    warnings.append(f"network: {ev.get('name')} {ev.get('command') or ev.get('summary')}"[:300])
                elif ev["kind"] == "note":
                    text = f"{ev.get('note')}: {ev.get('detail')}"
                    if text not in warnings:  # codex emits its config warnings twice
                        warnings.append(text)
                elif ev["kind"] == "usage":
                    progress["last_call"] = {k: ev.get(k) for k in
                                             ("input", "output", "cache_read", "cache_create")}
            write_progress(t, force)
            if any(e["kind"] == "usage" for e in new):
                tok = total_tokens(events)
                if tokens_cap and tok["fresh"] > tokens_cap:
                    return "tokens"
                if cache_cap and tok["cache_read"] > cache_cap:
                    return "cache_read_tokens"
            return None

        try:
            exec_result = backend_cls().execute(
                launch, walltime_s=bundle.caps.walltime_s, on_line=on_line,
                stdout_path=run_dir / TRANSCRIPT, stderr_path=run_dir / STDERR,
            )
        finally:
            # whatever happened: a stored credential must not outlive the run
            first_init = next((e for e in events if e.get("kind") == "init"), None)
            reported = brain.finish(run_dir, first_init.get("session_id") if first_init else None) or {}

    code, reason = classify(run_dir, bundle, exec_result, events)
    results = [e for e in events if e.get("kind") == "result"]
    inits = [e for e in events if e.get("kind") == "init"]
    progress["status"] = STATUS_OF[code]
    write_progress(exec_result.elapsed_s, force=True)
    tokens = total_tokens(events)
    tokens_host = host_total_tokens(events)
    if tokens_host and tokens["total"] and abs(tokens_host["total"] - tokens["total"]) > 0.05 * tokens["total"]:
        warnings.append(
            f"token accounting: per-call sum {tokens['total']:,} vs the host's session "
            f"total {tokens_host['total']:,} — the sum is what the caps acted on"
        )
    host_cost = results[-1].get("cost_usd") if results else None
    if host_cost is not None:
        cost, cost_source = host_cost, "host"
    else:
        est = estimate_cost_usd(tokens, bundle.brain.rates)
        cost, cost_source = est, ("rates" if est is not None else "none")
    config_ignored: list[dict] = []
    for e in events:
        for pair in e.get("ignored") or []:
            if pair not in config_ignored:
                config_ignored.append(pair)
    final_message = str(results[-1].get("text") or "") if results else ""
    if not final_message:
        # Codex: the result event has no text; the last agent message is the report
        texts = [e for e in events if e.get("kind") == "text"]
        final_message = (texts[-1].get("text") or texts[-1].get("snippet") or "") if texts else ""
    model_reported = reported.get("model_reported") or (inits[0].get("model") if inits else None)
    effort_reported = reported.get("effort_reported")
    # Claude Code's init and result events carry no effort field (2.1.318:
    # only ``per_turn_effort_active``), so on that host it stays unknown
    effort_source = reported.get("effort_source") or ("host" if effort_reported else "not reported by host")
    if model_reported and reported.get("model_reported") and bundle.brain.model \
            and model_reported != bundle.brain.model:
        warnings.append(f"model not applied: {bundle.brain.model} requested, the host ran {model_reported}")
    if effort_reported and bundle.brain.effort and effort_reported != bundle.brain.effort:
        warnings.append(f"effort not applied: {bundle.brain.effort} requested, the host ran {effort_reported}")
    manifest.update({
        "warnings": warnings,
        "effort_reported": effort_reported,  # from the host's own record (codex rollout); None = unknown
        "effort_source": effort_source,      # host | not reported by host
        "config_ignored": config_ignored,    # (source, key) pairs the host said it dropped
        "final_message": final_message,      # the brain's final report (result text, else its last message)
        "host_settings": {k: v for k, v in reported.items() if k not in ("model_reported", "effort_reported")} or None,
        "cost_source": cost_source,  # host | rates (brain.rates estimate) | none (killed, no rates)
        "ended": _now(), "status": STATUS_OF[code], "exit_code": code,
        "reason": reason, "elapsed_s": round(exec_result.elapsed_s, 1),
        "brain_returncode": exec_result.returncode,
        "stopped_by": exec_result.stopped_by,
        "session_id": (inits[0].get("session_id") if inits else None),
        "model_reported": model_reported,
        "network_calls": sum(1 for e in events if e.get("network") and not e.get("web")),
        "web_calls": sum(1 for e in events if e.get("web")),
        "web_in_solve": sum(1 for e in events if e.get("web") and e.get("stage") in WEB_FORBIDDEN),
        "web": [{"t": round(e["t"], 1), "stage": e.get("stage"), "tool": e.get("name"),
                 "target": e.get("target")} for e in events if e.get("web")],
        "tokens": tokens,            # per-call sum, deduplicated by message id: what the caps act on
        "cache_profile": cache_read_profile(events),  # the per-call cache-read sequence, summarized
        "tokens_host": tokens_host,  # the host's own session total, when the run ended on its own
        "cost_usd": cost,
        # a Claude run that ends its turn to wait gets one result event per
        # turn: num_turns and usage are per turn there (cost is cumulative)
        "num_turns": (sum(int(r.get("num_turns") or 0) for r in results) if results else None),
        "turn_ends": len(results),                 # result events: each one a full re-read on wake
        "compactions": [{"t": round(e["t"], 1), "pre_tokens": e.get("pre_tokens"),
                         "post_tokens": e.get("post_tokens")}
                        for e in events if e.get("kind") == "compaction"],
        "relaunches": relaunch_count(events),      # training commands run again with the same arguments
        "training_launches": training_launches(events),
    })
    _write_json(run_dir / MANIFEST, manifest)
    return code, run_dir


def _redact_prompt(argv: list[str], prompt: str) -> list[str]:
    """The prompt is saved on its own; the manifest's argv names it by file."""
    return ["<prompt.md>" if a == prompt else a for a in argv]
