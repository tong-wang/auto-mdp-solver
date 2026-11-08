"""The headless front door (AGENT_PLAN §16): bundle validation, the launch
manifest, cap enforcement, stall detection and the exit-code contract.

The brain under test is a *command* brain — a small script that emits the
Claude stream shape — so the suite needs neither a Claude login nor torch,
and each outcome is produced on purpose. Completion needs a built domain,
which no synthetic fixture has; the ``complete`` path is exercised by
stubbing the package-gate check, and the gate itself is tested in
``test_stage_gate.py``.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

from mdp_agent import (
    EXIT_BRAIN, EXIT_BUNDLE, EXIT_CAP, EXIT_COMPLETE, EXIT_INCOMPLETE, EXIT_STALL,
    BundleError, load_bundle, run_bundle,
)
from mdp_agent import run as run_mod
from mdp_agent import bundle as bundle_mod
from mdp_agent.bundle import parse_duration
from mdp_agent.brains import ClaudePrintBrain, CodexBrain, make_brain
from mdp_agent.events import (
    events_from_claude_line, events_from_codex_line, gate_from_command, total_tokens,
)
from mdp_agent.report import COLUMNS, row_for, tsv
from mdp_agent.run import in_container as _real_in_container  # bound before the autouse patch
from mdp_agent.__main__ import main as cli_main

FAKE_BRAIN = textwrap.dedent('''
    """A brain that emits the Claude stream shape; argv[1] picks the scenario."""
    import json, os, sys, time, pathlib

    mode = sys.argv[1]
    name = os.environ["FAKE_NAME"]

    def emit(d):
        sys.stdout.write(json.dumps(d) + "\\n"); sys.stdout.flush()

    def assistant(blocks, usage=None):
        msg = {"content": blocks}
        if usage: msg["usage"] = usage
        emit({"type": "assistant", "message": msg})

    def result(subtype="success", is_error=False, turns=3, cost=0.5):
        emit({"type": "result", "subtype": subtype, "is_error": is_error,
              "num_turns": turns, "total_cost_usd": cost, "duration_ms": 10,
              "session_id": "sess-1", "result": "done"})

    emit({"type": "system", "subtype": "init", "session_id": "sess-1", "model": "fake-1"})
    # the manifest must already be on disk when the brain starts
    manifest = json.loads(pathlib.Path("manifest.json").read_text())
    assistant([{"type": "text", "text": "manifest:" + manifest["status"]}])
    assistant([{"type": "tool_use", "id": "t1", "name": "Bash",
                "input": {"command": "$MDP_SOLVER_PYTHON -m mdp_stage %s --for build" % name}}],
              usage={"input_tokens": 100, "output_tokens": 20})
    emit({"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "PASS", "is_error": False}]}})

    if mode == "stall_file":
        pathlib.Path(name, "STALL.md").write_text("Need the target scenario confirmed.")
        result()
    elif mode == "ask_tool":
        assistant([{"type": "tool_use", "id": "t2", "name": "AskUserQuestion",
                    "input": {"questions": [{"question": "Which target?"}]}}])
        result()
    elif mode == "sleep":
        time.sleep(30); result()
    elif mode == "tokens":
        for _ in range(5):
            assistant([{"type": "text", "text": "thinking"}],
                      usage={"input_tokens": 1000, "output_tokens": 10})
        time.sleep(3)  # a brain over the cap is killed before it could report
        result()
    elif mode == "cache":
        # Opus at high effort on the real run: ~190k cached tokens re-read per call
        for _ in range(4):
            assistant([{"type": "text", "text": "reading"}],
                      usage={"input_tokens": 10, "output_tokens": 30,
                             "cache_read_input_tokens": 190000, "cache_creation_input_tokens": 500})
        time.sleep(3)
        result()
    elif mode == "network":
        # a web fetch during build (allowed), a gate into solve, then a web
        # search in solve (violation) and a shell curl (denied by flag in a
        # real host; here it just runs)
        assistant([{"type": "tool_use", "id": "w1", "name": "WebFetch",
                    "input": {"url": "https://example.org/paper"}}])
        assistant([{"type": "tool_use", "id": "g2", "name": "Bash",
                    "input": {"command": "$MDP_SOLVER_PYTHON -m mdp_stage %s --for solve" % name}}])
        assistant([{"type": "tool_use", "id": "w2", "name": "WebSearch",
                    "input": {"query": "secretary problem code github"}}])
        assistant([{"type": "tool_use", "id": "w3", "name": "Bash",
                    "input": {"command": "curl -s https://example.org/x"}}])
        assistant([{"type": "tool_use", "id": "w4", "name": "Bash",
                    "input": {"command": "python x.py"}}])
        result()
    elif mode == "turns":
        # a Claude run that ends its turn to wait for a background job: one
        # result event per turn, each with that turn's usage and num_turns,
        # cost cumulative; the training run is launched twice (killed, relaunched)
        launch = "cd %s; OMP_NUM_THREADS=1 $MDP_SOLVER_PYTHON %s_ppo_train.py -s standard --seed 42 --tag L1 > scratch/l1.log 2>&1" % (name, name)
        assistant([{"type": "tool_use", "id": "r1", "name": "Bash",
                    "input": {"command": launch, "run_in_background": True}}],
                  usage={"input_tokens": 5, "output_tokens": 15, "cache_read_input_tokens": 1000,
                         "cache_creation_input_tokens": 2})
        emit({"type": "result", "subtype": "success", "is_error": False, "num_turns": 7,
              "total_cost_usd": 1.0, "duration_ms": 10, "session_id": "sess-1", "result": "waiting",
              "usage": {"input_tokens": 10, "output_tokens": 20, "cache_read_input_tokens": 1000,
                        "cache_creation_input_tokens": 5}})
        emit({"type": "system", "subtype": "init", "session_id": "sess-1", "model": "fake-1"})
        emit({"type": "system", "subtype": "compact_boundary", "compact_metadata": {
              "trigger": "auto", "pre_tokens": 120416, "post_tokens": 13417,
              "cumulative_dropped_tokens": 106999, "duration_ms": 50620}})
        assistant([{"type": "tool_use", "id": "r2", "name": "Bash",
                    "input": {"command": launch, "run_in_background": True, "timeout": 7200000}}],
                  usage={"input_tokens": 1, "output_tokens": 2, "cache_read_input_tokens": 3000,
                         "cache_creation_input_tokens": 4})
        emit({"type": "result", "subtype": "success", "is_error": False, "num_turns": 2,
              "total_cost_usd": 1.5, "duration_ms": 10, "session_id": "sess-1", "result": "done",
              "usage": {"input_tokens": 1, "output_tokens": 2, "cache_read_input_tokens": 3000,
                        "cache_creation_input_tokens": 4}})
    elif mode == "max_turns":
        result(subtype="error_max_turns", is_error=True)
    elif mode == "crash":
        sys.exit(7)
    elif mode == "orphan":
        # a backgrounded "training job" that inherits stdout and outlives the brain
        import subprocess
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        result()
    elif mode == "clean":
        assistant([{"type": "tool_use", "id": "t3", "name": "Bash",
                    "input": {"command": "python -m mdp_stage %s --for package" % name}}])
        result()
    elif mode == "table":
        assistant([{"type": "tool_use", "id": "s1", "name": "Bash",
                    "input": {"command": "$MDP_SOLVER_PYTHON -m mdp_stage %s" % name}}])
        assistant([{"type": "tool_use", "id": "s2", "name": "Bash",
                    "input": {"command": "ls %s" % name}}])
        result()
    elif mode == "codex_notes":
        emit({"type": "thread.started", "thread_id": "th-2"})
        for _ in range(2):
            emit({"type": "item.completed", "item": {"id": "e", "type": "error", "message": "cfg warning"}})
            emit({"type": "item.completed", "item": {"id": "e", "type": "error", "message":
                  "Codex is ignoring 2 unrecognized configuration settings. Check for typos.\\n"
                  "  requirements (enterprise-managed requirements Baseline (8e)): `approval` is ignored.\\n"
                  "  requirements (enterprise-managed requirements Baseline (8e)): `sandbox` is ignored."}})
        emit({"type": "item.completed", "item": {"id": "m1", "type": "agent_message", "text": "working…"}})
        emit({"type": "item.completed", "item": {"id": "m2", "type": "agent_message",
              "text": "Final report: " + "x" * 300}})
        emit({"type": "turn.completed", "usage": {"input_tokens": 1, "cached_input_tokens": 0,
              "cache_write_input_tokens": 0, "output_tokens": 1, "reasoning_output_tokens": 0}})
    elif mode == "codex":
        # the Codex exec --json shape, as captured 2026-11-06
        emit({"type": "thread.started", "thread_id": "th-1"})
        emit({"type": "turn.started"})
        emit({"type": "item.started", "item": {"id": "i1", "type": "command_execution",
              "command": "/bin/bash -lc '$MDP_SOLVER_PYTHON -m mdp_stage %s --for build'" % name,
              "aggregated_output": "", "exit_code": None, "status": "in_progress"}})
        emit({"type": "item.completed", "item": {"id": "i1", "type": "command_execution",
              "command": "x", "aggregated_output": "PASS", "exit_code": 0, "status": "completed"}})
        pathlib.Path(name, "STALL.md").write_text("Codex needs the target confirmed.")
        emit({"type": "item.completed", "item": {"id": "i2", "type": "agent_message", "text": "stalled"}})
        emit({"type": "turn.completed", "usage": {"input_tokens": 300, "cached_input_tokens": 100,
              "cache_write_input_tokens": 0, "output_tokens": 20, "reasoning_output_tokens": 0}})
    else:
        raise SystemExit("unknown mode " + mode)
''')


@pytest.fixture
def bundle_dir(tmp_path, ir_doc):
    """A structurally valid bundle around the synthetic IR, with a command
    brain pointed at the fake script. ``mode`` is set per test by rewriting
    job.json."""
    root = tmp_path / "bundle"
    d = root / "tiny"
    d.mkdir(parents=True)
    (d / "tiny_schema.json").write_text(json.dumps(ir_doc))
    (d / "tiny.signoff.json").write_text(json.dumps(
        {"mdp_fingerprint": "abc", "signed_off": "2026-11-06", "restatement": "tiny.restatement.md"}))
    (d / "tiny.restatement.md").write_text("# tiny\n")
    (d / "tiny.runplan.draft.json").write_text(json.dumps(
        {"target": "base", "target_kind": "scenario", "strategy": "specialist",
         "escalation_budget": "1 round"}))
    script = tmp_path / "fake_brain.py"
    script.write_text(FAKE_BRAIN)
    (root / "job.json").write_text(json.dumps(_job(script, "clean")))
    return root


def _job(script, mode, **caps):
    base = {"walltime": "20s", "compute_preapproved": "5m", "escalation_rounds": 1}
    base.update(caps)
    return {
        "name": "tiny", "variant": "frozen", "caps": base,
        "brain": {"host": "command", "argv": [sys.executable, str(script), mode],
                  "env": {"FAKE_NAME": "tiny"}},
    }


def _set_mode(bundle_dir, mode, **caps):
    job = json.loads((bundle_dir / "job.json").read_text())
    job["brain"]["argv"][-1] = mode
    job["caps"].update(caps)
    (bundle_dir / "job.json").write_text(json.dumps(job))
    return load_bundle(bundle_dir)


@pytest.fixture(autouse=True)
def _inside_a_container(monkeypatch):
    """The suite's verdicts must not depend on where pytest runs: every test
    sees a containerized launcher unless it says otherwise."""
    monkeypatch.setattr(run_mod, "in_container", lambda: (True, "test"))


def _run(b, out, **kw):
    kw.setdefault("skip_preflight", True)
    return run_bundle(b, out, **kw)


def _manifest(run_dir):
    return json.loads((run_dir / "manifest.json").read_text())


def _events(run_dir):
    return [json.loads(l) for l in (run_dir / "events.jsonl").read_text().splitlines()]


# -- bundle ------------------------------------------------------------------


def test_bundle_loads_and_names_its_files(bundle_dir):
    b = load_bundle(bundle_dir)
    assert b.name == "tiny" and b.variant == "frozen"
    assert b.caps.walltime_s == 20 and b.caps.compute_preapproved_s == 300
    assert all(f.is_file() for f in b.required_files())


@pytest.mark.parametrize("value,secs", [("90m", 5400), ("4h", 14400), ("3600s", 3600), (45, 45), ("2d", 172800)])
def test_duration_grammar(value, secs):
    assert parse_duration(value) == secs


@pytest.mark.parametrize("bad", ["", "-5m", "soon", 0])
def test_duration_rejects(bad):
    with pytest.raises(BundleError):
        parse_duration(bad)


def test_bundle_without_draft_plan_is_refused(bundle_dir):
    (bundle_dir / "tiny" / "tiny.runplan.draft.json").unlink()
    with pytest.raises(BundleError, match="runplan.draft"):
        load_bundle(bundle_dir)


def test_bundle_with_stale_stall_marker_is_refused(bundle_dir):
    (bundle_dir / "tiny" / "STALL.md").write_text("old")
    with pytest.raises(BundleError, match="STALL"):
        load_bundle(bundle_dir)


def test_bundle_requires_walltime(bundle_dir):
    job = json.loads((bundle_dir / "job.json").read_text())
    del job["caps"]["walltime"]
    (bundle_dir / "job.json").write_text(json.dumps(job))
    with pytest.raises(BundleError, match="walltime"):
        load_bundle(bundle_dir)


def test_prompt_names_skill_first_and_states_caps(bundle_dir):
    b = load_bundle(bundle_dir)
    prompt = run_mod.compose_prompt(b, "auto-mdp-solver:mdp-solver")
    assert prompt.splitlines()[0] == "/auto-mdp-solver:mdp-solver tiny"
    assert "tiny.runplan.draft.json" in prompt
    assert "STALL.md" in prompt
    assert "up to 5m" in prompt and "walltime: 20s" in prompt
    b.caps.tokens, b.caps.cache_read_tokens = 1000, 2000
    prompt = run_mod.compose_prompt(b, "auto-mdp-solver:mdp-solver")
    assert "1,000 fresh" in prompt and "cache reads: 2,000" in prompt
    assert "at most 1 L2+ round" in prompt


# -- outcomes ---------------------------------------------------------------


def test_stall_file_is_the_result(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "stall_file")
    code, run_dir = _run(b, tmp_path / "runs", run_id="r1")
    assert code == EXIT_STALL
    stall = json.loads((run_dir / "stall.json").read_text())
    assert stall["source"] == "stall_file" and "target scenario" in stall["question"]
    m = _manifest(run_dir)
    assert m["status"] == "stall" and m["exit_code"] == EXIT_STALL
    assert m["started"] <= m["ended"]


def test_ask_tool_call_is_a_stall(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "ask_tool")
    code, run_dir = _run(b, tmp_path / "runs")
    assert code == EXIT_STALL
    assert json.loads((run_dir / "stall.json").read_text())["source"] == "ask_tool"


def test_manifest_exists_before_the_brain_starts(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "stall_file")
    _, run_dir = _run(b, tmp_path / "runs")
    texts = [e["snippet"] for e in _events(run_dir) if e["kind"] == "text"]
    assert "manifest:running" in texts
    m = _manifest(run_dir)
    assert m["argv"][0] == sys.executable and "<prompt.md>" not in m["argv"]
    assert (run_dir / "prompt.md").is_file()
    assert m["caps"]["walltime"] == "20s" and m["variant"] == "frozen"


def test_walltime_kills_and_reports_cap(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "sleep", walltime="2s")
    code, run_dir = _run(b, tmp_path / "runs")
    assert code == EXIT_CAP
    m = _manifest(run_dir)
    assert m["reason"] == "walltime" and m["stopped_by"] == "walltime"
    assert m["elapsed_s"] < 15


def test_token_cap_counts_fresh_tokens_not_cache_reads(bundle_dir, tmp_path):
    # the "tokens" mode emits 5 calls of 1000 in / 10 out (fresh 5050) after
    # the preamble's 120; none are cache reads
    b = _set_mode(bundle_dir, "tokens", tokens=2500)
    code, run_dir = _run(b, tmp_path / "runs")
    assert code == EXIT_CAP
    m = _manifest(run_dir)
    assert m["reason"] == "tokens" and m["cost_source"] == "none" and m["cost_usd"] is None
    # the same brain under a cap of 10k fresh ends normally
    b = _set_mode(bundle_dir, "tokens", tokens=10000)
    code, run_dir = _run(b, tmp_path / "runs")
    assert code == EXIT_INCOMPLETE and _manifest(run_dir)["tokens"]["fresh"] == 5170


def test_cache_read_cap_is_separate(bundle_dir, tmp_path):
    job = json.loads((bundle_dir / "job.json").read_text())
    job["brain"]["argv"][-1] = "cache"
    job["caps"]["cache_read_tokens"] = 500_000
    job["caps"]["tokens"] = 10_000
    (bundle_dir / "job.json").write_text(json.dumps(job))
    code, run_dir = _run(load_bundle(bundle_dir), tmp_path / "runs")
    assert code == EXIT_CAP
    m = _manifest(run_dir)
    assert m["reason"] == "cache_read_tokens" and m["tokens"]["fresh"] < 10_000
    prog = json.loads((run_dir / "progress.json").read_text())
    assert prog["tokens"]["cache_read_per_call"] > 100_000 and prog["last_call"]["cache_read"] == 190_000


def test_cost_estimate_from_rates_when_the_host_reports_none(bundle_dir, tmp_path):
    job = json.loads((bundle_dir / "job.json").read_text())
    job["brain"]["argv"][-1] = "tokens"
    job["brain"]["rates"] = {"input": 5, "output": 25, "cache_read": 0.5, "cache_create": 6.25}
    job["caps"]["tokens"] = 2500
    (bundle_dir / "job.json").write_text(json.dumps(job))
    code, run_dir = _run(load_bundle(bundle_dir), tmp_path / "runs")
    assert code == EXIT_CAP
    m = _manifest(run_dir)
    assert m["cost_source"] == "rates" and m["cost_usd"] is not None and m["cost_usd"] > 0
    row = row_for(run_dir)
    assert row["cost_source"] == "rates" and row["tokens_fresh"] == m["tokens"]["fresh"]
    # a host-reported cost wins over the estimate
    job["brain"]["argv"][-1] = "stall_file"
    (bundle_dir / "job.json").write_text(json.dumps(job))
    _, run_dir = _run(load_bundle(bundle_dir), tmp_path / "runs")
    assert _manifest(run_dir)["cost_source"] == "host" and _manifest(run_dir)["cost_usd"] == 0.5


def test_bad_rates_are_refused(bundle_dir):
    job = json.loads((bundle_dir / "job.json").read_text())
    job["brain"]["rates"] = {"input": 5, "bogus": 1}
    (bundle_dir / "job.json").write_text(json.dumps(job))
    with pytest.raises(BundleError, match="brain.rates"):
        load_bundle(bundle_dir)


def test_brain_reported_turn_cap_is_a_cap(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "max_turns")
    code, run_dir = _run(b, tmp_path / "runs")
    assert code == EXIT_CAP
    assert _manifest(run_dir)["reason"] == "max_turns"


def test_brain_crash_without_result(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "crash")
    code, run_dir = _run(b, tmp_path / "runs")
    assert code == EXIT_BRAIN
    assert _manifest(run_dir)["brain_returncode"] == 7


def test_launcher_returns_when_the_brain_exits_even_if_a_child_holds_stdout(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "orphan", walltime="25s")
    code, run_dir = _run(b, tmp_path / "runs")
    m = _manifest(run_dir)
    assert m["elapsed_s"] < 10, "waited for a grandchild's EOF instead of the brain's exit"
    assert code == EXIT_INCOMPLETE and m["stopped_by"] is None


def test_clean_end_without_package_is_incomplete(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "clean")
    code, run_dir = _run(b, tmp_path / "runs")
    assert code == EXIT_INCOMPLETE
    assert (run_dir / "gate_final.txt").read_text()  # the gate's report is kept


def test_complete_when_package_gate_passes(bundle_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "is_complete", lambda d, n: (True, "stubbed PASS"))
    b = _set_mode(bundle_dir, "clean")
    code, run_dir = _run(b, tmp_path / "runs")
    assert code == EXIT_COMPLETE
    m = _manifest(run_dir)
    assert m["status"] == "complete" and m["cost_usd"] == 0.5 and m["num_turns"] == 3
    assert m["tokens"]["total"] == 120 and m["tokens"]["fresh"] == 120 and m["cost_source"] == "host"


def test_run_folder_is_a_copy_not_the_bundle(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "stall_file")
    _, run_dir = _run(b, tmp_path / "runs")
    assert (run_dir / "tiny" / "STALL.md").is_file()
    assert not (bundle_dir / "tiny" / "STALL.md").exists()


def test_codex_shaped_brain_runs_through_the_same_launcher(bundle_dir, tmp_path):
    job = json.loads((bundle_dir / "job.json").read_text())
    job["brain"]["argv"][-1] = "codex"
    job["brain"]["stream"] = "codex"
    (bundle_dir / "job.json").write_text(json.dumps(job))
    b = load_bundle(bundle_dir)
    code, run_dir = _run(b, tmp_path / "runs")
    assert code == EXIT_STALL
    m = _manifest(run_dir)
    assert m["session_id"] == "th-1" and m["tokens"]["total"] == 320
    evs = _events(run_dir)  # the Claude-shaped preamble lines are ignored by the codex parser
    assert [e["kind"] for e in evs] == ["init", "gate", "tool_result", "text", "usage", "result"]
    assert evs[1]["op"] == "build" and evs[1]["name"] == "shell"
    row = row_for(run_dir)
    assert row["gate_calls"] == 1 and row["t_build"] is not None


# -- brains ------------------------------------------------------------------


@pytest.fixture
def plugin_dir(tmp_path):
    """A stand-in plugin: the manifest and the conductor skill, nothing else
    (the suite must not read the real plugin/)."""
    p = tmp_path / "plugin"
    (p / ".claude-plugin").mkdir(parents=True)
    (p / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "auto-mdp-solver", "version": "9.9.9"}))
    for name in ("mdp-solver", "mdp-build"):
        (p / "skills" / name).mkdir(parents=True)
        (p / "skills" / name / "SKILL.md").write_text(f"# {name}\n")
    return p


def _with_brain(bundle_dir, **brain):
    job = json.loads((bundle_dir / "job.json").read_text())
    job["brain"] = brain
    (bundle_dir / "job.json").write_text(json.dumps(job))
    return load_bundle(bundle_dir)


def test_claude_brain_argv_and_skill(bundle_dir, plugin_dir):
    b = _with_brain(bundle_dir, host="claude", plugin_dir=str(plugin_dir), model="m-1",
                    effort="high", extra_args=["--settings", "x.json"])
    b.caps.max_turns, b.caps.budget_usd = 50, 3.5
    brain = make_brain(b)
    assert isinstance(brain, ClaudePrintBrain)
    assert brain.skill_name() == "auto-mdp-solver:mdp-solver" and brain.plugin_version() == "9.9.9"
    launch = brain.launch("PROMPT", bundle_dir, {"HOME": "/h"})
    a = launch.argv
    assert a[:3] == ["claude", "-p", "PROMPT"]
    assert a[a.index("--plugin-dir") + 1] == str(plugin_dir)
    assert a[a.index("--permission-mode") + 1] == "bypassPermissions"
    assert "--output-format" in a and "stream-json" in a and "--verbose" in a
    assert a[a.index("--max-turns") + 1] == "50" and a[a.index("--max-budget-usd") + 1] == "3.5"
    assert a[a.index("--model") + 1] == "m-1" and a[-2:] == ["--settings", "x.json"]
    assert a[a.index("--effort") + 1] == "high"
    denied = a[a.index("--disallowedTools") + 1]
    assert "Bash(curl *)" in denied and "Bash(git clone *)" in denied and "WebSearch" not in denied
    assert brain.describe()["tools_denied"] == list(bundle_mod.DEFAULT_TOOLS_DENIED)
    assert launch.env["HOME"] == "/h"
    assert brain.describe()["effort"] == "high"


def test_tools_denied_is_configurable_and_empty_means_no_flag(bundle_dir, plugin_dir):
    b = _with_brain(bundle_dir, host="claude", plugin_dir=str(plugin_dir), model="m", effort="high",
                    tools_denied=[])
    a = make_brain(b).launch("P", bundle_dir, {}).argv
    assert "--disallowedTools" not in a
    b = _with_brain(bundle_dir, host="claude", plugin_dir=str(plugin_dir), model="m", effort="high",
                    tools_denied=["WebSearch", "WebFetch", "Bash(curl *)"])
    a = make_brain(b).launch("P", bundle_dir, {}).argv
    assert a[a.index("--disallowedTools") + 1] == "WebSearch,WebFetch,Bash(curl *)"


def test_network_calls_are_counted_and_warned(bundle_dir, tmp_path):
    from mdp_agent.events import is_network_command

    assert is_network_command("curl -s https://x") and is_network_command("pip install scipy")
    assert is_network_command("$P -m pip install -r r.txt") and is_network_command("git clone a b")
    assert not is_network_command("$P -m mdp_stage tiny --for build")
    assert not is_network_command("python inv_single_ppo_train.py --steps 2000000")
    # the lean secretary run's false positive: a URL inside a heredoc writing a file
    assert not is_network_command("cd d; cat > CLAUDE.md <<'EOF'\nsee https://example.org\ncurl later\nEOF\nls")
    assert not is_network_command("grep -n https:// README.md") and not is_network_command("git status")
    assert is_network_command("cd d && nohup wget http://x &") and is_network_command("timeout 30 curl x")
    assert is_network_command("sudo apt-get install -y foo") and is_network_command("uv pip install x")
    web = json.dumps({"type": "assistant", "message": {"id": "m9", "content": [
        {"type": "tool_use", "id": "w", "name": "WebSearch", "input": {"query": "secretary problem"}}]}})
    (ev,) = events_from_claude_line(web, 1.0)
    assert ev["network"] is True
    job = json.loads((bundle_dir / "job.json").read_text())
    job["brain"]["argv"][-1] = "network"
    (bundle_dir / "job.json").write_text(json.dumps(job))
    _, run_dir = _run(load_bundle(bundle_dir), tmp_path / "runs")
    m = _manifest(run_dir)
    assert m["web_calls"] == 2 and m["web_in_solve"] == 1 and m["network_calls"] == 1
    assert [w["stage"] for w in m["web"]] == ["build", "solve"]
    assert m["web"][0]["target"] == "https://example.org/paper"
    assert sum("web in solve" in w for w in m["warnings"]) == 1
    assert sum("network:" in w for w in m["warnings"]) == 1
    row = row_for(run_dir)
    assert (row["web_calls"], row["web_in_solve"], row["network_calls"]) == (2, 1, 1)
    stages = [e.get("stage") for e in _events(run_dir) if e["kind"] in ("tool_call", "gate")]
    assert stages[:2] == ["build", "build"]  # a gate is tagged with the op it opens; the fetch follows in build


def test_prompt_states_the_web_rule_by_stage(bundle_dir):
    prompt = run_mod.compose_prompt(load_bundle(bundle_dir), "auto-mdp-solver:mdp-solver")
    assert "During `mdp-build` you may search and fetch" in prompt
    assert "never by copying code" in prompt and "From `mdp-solve` on" in prompt


def test_claude_brain_needs_a_plugin_dir(bundle_dir, monkeypatch):
    monkeypatch.delenv("MDP_AGENT_PLUGIN_DIR", raising=False)
    b = _with_brain(bundle_dir, host="claude")
    with pytest.raises(BundleError, match="plugin_dir"):
        make_brain(b)


def _fake_codex_login(monkeypatch):
    """Stand in for `codex login --with-api-key`: record the call, write the
    auth file the real one writes (0.167.0 shape)."""
    calls = []

    def login(home, key):
        calls.append((home, key))
        (home / "auth.json").write_text(json.dumps({"auth_mode": "apikey", "OPENAI_API_KEY": key}))

    monkeypatch.setattr("mdp_agent.brains.codex_login_with_key", login)
    return calls


def test_codex_brain_links_skills_and_composes_argv(bundle_dir, plugin_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    logins = _fake_codex_login(monkeypatch)
    b = _with_brain(bundle_dir, host="codex", plugin_dir=str(plugin_dir), model="gpt-x",
                    effort="high", extra_args=["-c", "model_provider=deepseek"])
    brain = make_brain(b)
    assert isinstance(brain, CodexBrain) and brain.auth == "apikey"
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    brain.prepare(run_dir)
    links = sorted(p.name for p in (run_dir / ".agents" / "skills").iterdir())
    assert links == ["mdp-build", "mdp-solver"]
    assert (run_dir / ".agents" / "skills" / "mdp-solver" / "SKILL.md").is_file()
    brain.prepare(run_dir)  # idempotent: one login, the stored key reused
    assert logins == [(run_dir / ".codex_home", "sk-test")]
    launch = brain.launch("PROMPT", run_dir, {"HOME": "/h"})
    a = launch.argv
    assert launch.env["CODEX_HOME"] == str(run_dir / ".codex_home") and launch.env["HOME"] == "/h"
    assert "sk-test" not in " ".join(a)
    assert "preferred_auth_method" not in " ".join(a)  # ignored by 0.167.0; the stored login is the auth
    assert brain.describe()["auth"] == "apikey" and brain.describe()["codex_home"] == ".codex_home"
    assert any("removed when the launcher finishes" in c for c in brain.cautions())
    assert a[:3] == ["codex", "exec", "--json"]
    assert "--dangerously-bypass-approvals-and-sandbox" in a and "--skip-git-repo-check" in a
    assert "--ignore-user-config" in a
    assert brain.invocation("tiny") == "$auto-mdp-solver:mdp-solver tiny"
    prompt = run_mod.compose_prompt(b, brain.skill_name(), brain.invocation("tiny"))
    assert prompt.splitlines()[0] == "$auto-mdp-solver:mdp-solver tiny"
    b.caps.budget_usd, b.caps.tokens = 5.0, 100
    cautions = brain.cautions()
    assert any("enforces no budget_usd" in c for c in cautions)
    assert any("not enforced" in c for c in cautions)
    assert any("act after the fact" in c for c in cautions)
    assert a[a.index("-C") + 1] == str(run_dir) and a[a.index("-m") + 1] == "gpt-x"
    assert a[-3:] == ["-c", "model_provider=deepseek", "PROMPT"]
    assert a[a.index("-m") + 2:a.index("-m") + 4] == ["-c", 'model_reasoning_effort="high"']
    assert not brain.enforces_turns and not brain.enforces_budget


def test_codex_auth_needs_a_key_or_an_operator_home(bundle_dir, plugin_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY_FILE", raising=False)
    monkeypatch.setattr("mdp_agent.brains.shutil.which", lambda name: "/usr/bin/x")
    b = _with_brain(bundle_dir, host="codex", plugin_dir=str(plugin_dir), model="gpt-5.6", effort="high")
    brain = make_brain(b)
    assert brain.auth is None
    (problem,) = brain.preflight()
    assert "OPENAI_API_KEY" in problem and "brain.env.CODEX_HOME" in problem
    # a key file: read at login time, never on argv
    keyfile = tmp_path / "key.txt"
    keyfile.write_text("sk-from-file\n")
    logins = _fake_codex_login(monkeypatch)
    b = _with_brain(bundle_dir, host="codex", plugin_dir=str(plugin_dir), model="gpt-5.6",
                    effort="high", env={"OPENAI_API_KEY_FILE": str(keyfile)})
    brain = make_brain(b)
    assert brain.auth == "apikey" and brain.preflight() == []
    run_dir = tmp_path / "r1"
    run_dir.mkdir()
    brain.prepare(run_dir)
    assert logins == [(run_dir / ".codex_home", "sk-from-file")]
    # an operator's own home: no login of ours, that home's rules apply
    b = _with_brain(bundle_dir, host="codex", plugin_dir=str(plugin_dir), model="gpt-5.6",
                    effort="high", env={"CODEX_HOME": "/h/.codex"})
    brain = make_brain(b)
    assert brain.auth == "home" and brain.preflight() == []
    run_dir = tmp_path / "r2"
    run_dir.mkdir()
    brain.prepare(run_dir)
    assert logins == [(tmp_path / "r1" / ".codex_home", "sk-from-file")]  # unchanged
    assert brain.launch("P", run_dir, {}).env["CODEX_HOME"] == "/h/.codex"
    assert any("managed requirements apply" in c for c in brain.cautions())
    assert brain.describe()["codex_home"] == "/h/.codex"


def test_codex_finish_removes_the_key_and_reads_the_rollout(bundle_dir, plugin_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    _fake_codex_login(monkeypatch)
    b = _with_brain(bundle_dir, host="codex", plugin_dir=str(plugin_dir), model="gpt-x", effort="high")
    brain = make_brain(b)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    brain.prepare(run_dir)
    home = run_dir / ".codex_home"
    assert (home / "auth.json").is_file()
    # nothing to read back yet: the brain never ran
    assert brain.finish(run_dir) == {} and not (home / "auth.json").exists()
    # the rollout codex writes (0.167.0 shape, as captured from the smoke run)
    sess = home / "sessions" / "2026" / "11" / "06"
    sess.mkdir(parents=True)

    def rollout(thread, effort):
        (sess / f"rollout-2026-11-06T18-01-42-{thread}.jsonl").write_text("\n".join([
            json.dumps({"type": "session_meta", "payload": {"id": thread}}),
            json.dumps({"type": "turn_context", "payload": {
                "model": "gpt-x", "effort": effort, "approval_policy": "never",
                "sandbox_policy": {"type": "danger-full-access"}}}),
        ]) + "\n")

    rollout("th-old", "low")      # an older session in a shared (operator) home
    rollout("th-this", "medium")  # this run's, named by its thread id
    facts = brain.finish(run_dir, "th-this")
    assert facts["model_reported"] == "gpt-x" and facts["effort_reported"] == "medium"
    assert facts["approval_policy"] == "never" and facts["sandbox_policy"] == "danger-full-access"
    assert facts["rollout"].endswith("th-this.jsonl")
    assert brain.finish(run_dir, "th-old")["effort_reported"] == "low"
    assert brain.finish(run_dir, "th-none") == {}  # no guess from another session's record
    # without an id: the newest file
    import os, time
    os.utime(sess / "rollout-2026-11-06T18-01-42-th-old.jsonl", (time.time() + 100, time.time() + 100))
    assert brain.finish(run_dir)["effort_reported"] == "low"


def test_manifest_records_what_the_host_says_it_ran(bundle_dir, tmp_path):
    from mdp_agent.brains import CommandBrain

    class Reporting(CommandBrain):
        def finish(self, run_dir, session_id=None):
            (run_dir / "finished").write_text(session_id or "")
            return {"model_reported": "fake-model", "effort_reported": "low", "sandbox_policy": "none"}

    job = json.loads((bundle_dir / "job.json").read_text())
    job["brain"]["argv"][-1] = "clean"
    job["brain"]["model"], job["brain"]["effort"] = "fake-model", "high"
    (bundle_dir / "job.json").write_text(json.dumps(job))
    b = load_bundle(bundle_dir)
    _, run_dir = _run(b, tmp_path / "runs", brain=Reporting(b))
    m = _manifest(run_dir)
    assert (run_dir / "finished").read_text() == m["session_id"] != ""  # the host's id reaches finish
    assert m["model_reported"] == "fake-model" and m["effort_reported"] == "low"
    assert m["host_settings"] == {"sandbox_policy": "none"}
    assert [w for w in m["warnings"] if w.startswith("effort not applied")] == \
        ["effort not applied: high requested, the host ran low"]
    assert not any(w.startswith("model not applied") for w in m["warnings"])


def test_codex_config_ignored_lines_are_parsed():
    msg = ("Codex is ignoring 3 unrecognized configuration settings. Check for typos or deprecated settings.\n"
           "  requirements (enterprise-managed requirements Baseline (8effda66)): `approval` is ignored.\n"
           "  requirements (enterprise-managed requirements Baseline (8effda66)): `model_reasoning_effort` is ignored.\n"
           "  session-flags: `preferred_auth_method` is ignored.")
    (ev,) = events_from_codex_line(json.dumps({"type": "item.completed",
                                               "item": {"id": "e", "type": "error", "message": msg}}), 1.0)
    assert ev["kind"] == "note" and ev["note"] == "config_ignored"
    assert [i["key"] for i in ev["ignored"]] == ["approval", "model_reasoning_effort", "preferred_auth_method"]
    assert ev["ignored"][0]["source"].startswith("requirements (enterprise-managed")
    assert ev["ignored"][2]["source"] == "session-flags"
    # a plain host error stays what it was
    (ev,) = events_from_codex_line(json.dumps({"type": "item.completed",
                                               "item": {"id": "e", "type": "error", "message": "boom"}}), 1.0)
    assert ev["note"] == "host_error" and "ignored" not in ev


def test_context_knobs_are_parsed_passed_and_recorded(bundle_dir, plugin_dir, tmp_path, monkeypatch):
    from mdp_agent.events import cache_read_profile
    job = json.loads((bundle_dir / "job.json").read_text())
    # default: off, host default
    b = load_bundle(bundle_dir)
    assert b.context.as_dict() == {"lean_reading": False, "autocompact_tokens": None}
    assert "Reading discipline" not in run_mod.compose_prompt(b, "s")
    # validation
    for bad in ({"lean_reading": "yes"}, {"autocompact_tokens": 0}, {"autocompact_tokens": True},
                {"window": 1}, "x"):
        job["context"] = bad
        (bundle_dir / "job.json").write_text(json.dumps(job))
        with pytest.raises(BundleError, match="job.context"):
            load_bundle(bundle_dir)
    # set: the prompt rule and the host flag, recorded in the manifest and the report
    job["context"] = {"lean_reading": True, "autocompact_tokens": 150_000}
    job["brain"]["argv"][-1] = "clean"
    (bundle_dir / "job.json").write_text(json.dumps(job))
    b = load_bundle(bundle_dir)
    prompt = run_mod.compose_prompt(b, "s")
    assert "Reading discipline" in prompt and "the one shipped example" in prompt
    _, run_dir = _run(b, tmp_path / "runs")
    m = _manifest(run_dir)
    assert m["context"] == {"lean_reading": True, "autocompact_tokens": 150_000}
    assert m["cache_profile"]["calls"] == m["tokens"]["calls"]
    row = row_for(run_dir)
    assert row["lean_reading"] is True and row["autocompact"] == 150_000
    assert "cache_read_slope" in COLUMNS and "autocompact" in COLUMNS
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    _fake_codex_login(monkeypatch)
    for host, flag in (("claude", "--autocompact"), ("codex", "-c")):
        bb = _with_brain(bundle_dir, host=host, plugin_dir=str(plugin_dir), model="m", effort="high")
        brain = make_brain(bb)
        a = brain.launch("P", tmp_path / f"r-{host}", {}).argv
        i = a.index(flag) if host == "claude" else a.index("model_auto_compact_token_limit=150000") - 1
        assert a[i] == flag and a[i + 1] in ("150000", "model_auto_compact_token_limit=150000")
        assert any("autocompact_tokens=150,000" in c for c in brain.cautions())
    # the profile: a growing re-read is a positive slope per call
    evs = [{"kind": "usage", "cache_read": v, "message_id": f"m{i}"} for i, v in enumerate((100, 200, 300))]
    evs.append({"kind": "usage", "cache_read": 999, "message_id": "m2"})  # a duplicate block: skipped
    assert cache_read_profile(evs) == {"calls": 3, "first": 100, "last": 300, "max": 300, "mean": 200, "slope": 100.0}
    assert cache_read_profile([evs[0]])["slope"] is None
    assert cache_read_profile([])["calls"] == 0


def test_a_run_outside_a_container_is_recorded_as_such(bundle_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_mod, "in_container", lambda: (False, "no container marker"))
    b = _set_mode(bundle_dir, "clean")
    _, run_dir = _run(b, tmp_path / "runs")
    m = _manifest(run_dir)
    assert m["containerized"] == {"inside": False, "evidence": "no container marker"}
    assert m["warnings"][0].startswith("not in a container") and "env/" in m["warnings"][0]
    assert row_for(run_dir)["containerized"] is False and "containerized" in COLUMNS
    # check says it too, before anything is launched
    assert cli_main(["check", str(bundle_dir)]) == 0
    assert "caution: not in a container" in capsys.readouterr().out
    # inside one: a fact in the manifest, no warning
    monkeypatch.setattr(run_mod, "in_container", lambda: (True, "/.dockerenv"))
    _, run_dir = _run(b, tmp_path / "runs")
    m = _manifest(run_dir)
    assert m["containerized"] == {"inside": True, "evidence": "/.dockerenv"}
    assert not any(w.startswith("not in a container") for w in m["warnings"])
    assert row_for(run_dir)["containerized"] is True


def test_container_markers(monkeypatch, tmp_path):
    for var in ("container", "APPTAINER_CONTAINER", "SINGULARITY_CONTAINER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("container", "podman")
    assert _real_in_container() == (True, "$container")
    monkeypatch.delenv("container")
    real_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self: str(self) == "/.dockerenv" or real_exists(self))
    assert _real_in_container() == (True, "/.dockerenv")
    monkeypatch.setattr(Path, "exists", lambda self: False)
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: "0::/system.slice/docker-abc.scope\n")
    assert _real_in_container() == (True, "/proc/1/cgroup: docker")
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: "0::/init.scope\n")
    assert _real_in_container() == (False, "no container marker")


def test_identical_host_notes_are_recorded_once(bundle_dir, tmp_path):
    job = json.loads((bundle_dir / "job.json").read_text())
    job["brain"]["argv"][-1] = "codex_notes"
    job["brain"]["stream"] = "codex"
    (bundle_dir / "job.json").write_text(json.dumps(job))
    _, run_dir = _run(load_bundle(bundle_dir), tmp_path / "runs")
    m = _manifest(run_dir)
    notes = [w for w in m["warnings"] if w.startswith("host_error")]
    assert notes == ["host_error: cfg warning"]
    assert len([w for w in m["warnings"] if w.startswith("config_ignored")]) == 1
    # the structured pairs reach the manifest (first Codex container run: they did not)
    assert m["config_ignored"] == [
        {"source": "requirements (enterprise-managed requirements Baseline (8e))", "key": "approval"},
        {"source": "requirements (enterprise-managed requirements Baseline (8e))", "key": "sandbox"},
    ]
    # Codex's result carries no text: the last agent message is the final report, in full
    assert m["final_message"] == "Final report: " + "x" * 300


def test_exemplar_bundle_is_a_recorded_caution(bundle_dir, plugin_dir, tmp_path, monkeypatch):
    (plugin_dir / "skills" / "mdp-solver" / "examples" / "tiny").mkdir(parents=True)
    b = _with_brain(bundle_dir, host="claude", plugin_dir=str(plugin_dir), model="opus", effort="high")
    brain = make_brain(b)
    (caution,) = brain.cautions()
    assert "shipped exemplar" in caution and "not evidence" in caution
    # a non-exemplar name: nothing to say
    (plugin_dir / "skills" / "mdp-solver" / "examples" / "tiny").rmdir()
    assert make_brain(b).cautions() == []


def test_cautions_land_in_the_manifest_at_launch(bundle_dir, tmp_path, monkeypatch):
    from mdp_agent.brains import CommandBrain

    monkeypatch.setattr(CommandBrain, "cautions", lambda self: ["scaffolding only"])
    b = _set_mode(bundle_dir, "stall_file")
    _, run_dir = _run(b, tmp_path / "runs")
    assert _manifest(run_dir)["warnings"] == ["scaffolding only"]


def test_result_runs_counts_qualifying_runs_only(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "stall_file")
    _, run_dir = _run(b, tmp_path / "runs")
    dom = run_dir / "tiny"
    (dom / "tiny.runplan.json").write_text(json.dumps({"target": "base"}))
    res = dom / "results" / "base"
    for name, files in {"benchmark": ["dp.tsv"], "run_a": ["m.zip", "e.tsv"],
                        "run_b": ["m.zip", "e.tsv"], "figures": ["f.png"],
                        "half": ["m.zip"]}.items():
        (res / name).mkdir(parents=True)
        for f in files:
            (res / name / f).write_text("")
    row = row_for(run_dir)
    assert row["runplan_target"] == "base" and row["result_runs"] == 2


def test_unknown_brain_or_stream_is_refused(bundle_dir):
    with pytest.raises(BundleError, match="brain.host"):
        make_brain(_with_brain(bundle_dir, host="gemini"))
    with pytest.raises(BundleError, match="brain.stream"):
        make_brain(_with_brain(bundle_dir, host="command", argv=["x"], stream="weird"))


# -- preflight ---------------------------------------------------------------


def test_preflight_probe_shape_and_bad_interpreter(tmp_path):
    env = run_mod.probe_interpreter(sys.executable, need_domain=False)
    assert env["ok"] is True and env["missing"] == [] and env["harness_version"]
    bad = run_mod.probe_interpreter(str(tmp_path / "nope"))
    assert "error" in bad


def test_preflight_refuses_version_mismatch_and_missing_binary(bundle_dir, plugin_dir, monkeypatch):
    b = _with_brain(bundle_dir, host="claude", plugin_dir=str(plugin_dir))  # plugin 9.9.9
    brain = make_brain(b)
    monkeypatch.setattr(run_mod, "probe_interpreter", lambda py, need_domain=True: {
        "python": "3.12.0", "ok": True, "missing": [], "harness_version": "0.0.1"})
    monkeypatch.setattr("mdp_agent.brains.shutil.which", lambda name: None)
    problems = run_mod.preflight(b, brain, sys.executable)
    assert any("not on PATH" in p for p in problems)
    assert any("harness 0.0.1" in p and "plugin 9.9.9" in p for p in problems)
    with pytest.raises(BundleError, match="preflight"):
        run_bundle(b, bundle_dir / "runs", brain=brain)


def test_preflight_passes_when_everything_matches(bundle_dir, plugin_dir, monkeypatch):
    b = _with_brain(bundle_dir, host="claude", plugin_dir=str(plugin_dir), model="opus", effort="high")
    brain = make_brain(b)
    monkeypatch.setattr(run_mod, "probe_interpreter", lambda py, need_domain=True: {
        "python": "3.12.0", "ok": True, "missing": [], "harness_version": "9.9.9"})
    monkeypatch.setattr("mdp_agent.brains.shutil.which", lambda name: "/usr/bin/claude")
    assert run_mod.preflight(b, brain, sys.executable) == []


def test_unset_model_or_effort_fails_preflight(bundle_dir, plugin_dir, monkeypatch):
    """The first real run (vanda, 2026-11-06) defaulted to Sonnet with the
    model unset — below the plugin's floor — and the host records no effort."""
    monkeypatch.setattr(run_mod, "probe_interpreter", lambda py, need_domain=True: {
        "python": "3.12.0", "ok": True, "missing": [], "harness_version": "9.9.9"})
    monkeypatch.setattr("mdp_agent.brains.shutil.which", lambda name: "/usr/bin/x")
    b = _with_brain(bundle_dir, host="claude", plugin_dir=str(plugin_dir))
    problems = run_mod.preflight(b, make_brain(b), sys.executable)
    assert any("brain.model is unset" in p and "Opus 5" in p for p in problems)
    assert any("brain.effort is unset" in p for p in problems)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    b = _with_brain(bundle_dir, host="codex", plugin_dir=str(plugin_dir), model="gpt-5.6")
    (problem,) = run_mod.preflight(b, make_brain(b), sys.executable)
    assert "brain.effort" in problem


def test_manifest_states_model_and_effort_as_passed(bundle_dir, tmp_path):
    job = json.loads((bundle_dir / "job.json").read_text())
    job["brain"]["argv"][-1] = "stall_file"
    job["brain"]["model"], job["brain"]["effort"] = "fake-model", "max"
    (bundle_dir / "job.json").write_text(json.dumps(job))
    _, run_dir = _run(load_bundle(bundle_dir), tmp_path / "runs")
    m = _manifest(run_dir)
    assert (m["model"], m["effort"], m["model_reported"]) == ("fake-model", "max", "fake-1")
    assert row_for(run_dir)["model"] == "fake-1"


def test_missing_domain_extra_is_named(bundle_dir, plugin_dir, monkeypatch):
    b = _with_brain(bundle_dir, host="claude", plugin_dir=str(plugin_dir), model="opus", effort="high")
    brain = make_brain(b)
    monkeypatch.setattr(run_mod, "probe_interpreter", lambda py, need_domain=True: {
        "python": "3.12.0", "ok": True, "missing": ["torch", "stable_baselines3"], "harness_version": "9.9.9"})
    monkeypatch.setattr("mdp_agent.brains.shutil.which", lambda name: "/usr/bin/claude")
    (problem,) = run_mod.preflight(b, brain, sys.executable)
    assert "torch" in problem and "the brain must not" in problem


# -- progress + init check ---------------------------------------------------


def test_progress_file_and_init_skill_warning(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "stall_file")
    _, run_dir = _run(b, tmp_path / "runs")
    prog = json.loads((run_dir / "progress.json").read_text())
    assert prog["status"] == "stall" and prog["gates"][0]["op"] == "build"
    assert prog["events"] > 0 and prog["tokens"]["total"] == 120 and prog["tokens"]["calls"] == 1
    # the fake init lists no skills at all -> no claim either way
    assert _manifest(run_dir)["warnings"] == []


def test_init_without_the_conductor_skill_is_a_warning():
    line = json.dumps({"type": "system", "subtype": "init", "session_id": "s", "model": "m",
                       "skills": ["other:skill"], "permissionMode": "bypassPermissions",
                       "plugins": [{"name": "auto-mdp-solver", "version": "0.12.0"}]})
    (ev,) = events_from_claude_line(line, 0.1)
    assert ev["skills"] == ["other:skill"] and ev["plugins"] == ["auto-mdp-solver@0.12.0"]
    assert ev["permission_mode"] == "bypassPermissions"


# -- events -----------------------------------------------------------------


def test_codex_stream_normalization():
    started = json.dumps({"type": "item.started", "item": {"id": "i", "type": "command_execution",
                          "command": "/bin/bash -lc 'python -m mdp_stage tiny --for solve'",
                          "status": "in_progress"}})
    (ev,) = events_from_codex_line(started, 2.0)
    assert ev["kind"] == "gate" and ev["op"] == "solve" and ev["name"] == "shell"
    done = json.dumps({"type": "item.completed", "item": {"id": "i", "type": "command_execution",
                       "command": "x", "aggregated_output": "boom", "exit_code": 1, "status": "failed"}})
    (ev,) = events_from_codex_line(done, 2.5)
    assert ev["kind"] == "tool_result" and ev["is_error"] is True
    turn = json.dumps({"type": "turn.completed", "usage": {"input_tokens": 50, "cached_input_tokens": 20,
                       "cache_write_input_tokens": 5, "output_tokens": 7}})
    evs = events_from_codex_line(turn, 3.0)
    assert [e["kind"] for e in evs] == ["usage", "result"]
    assert total_tokens(evs) == {"input": 30, "output": 7, "cache_read": 20, "cache_create": 5,
                                 "calls": 1, "fresh": 42, "total": 62}
    failed = json.dumps({"type": "turn.failed", "error": {"message": "quota"}})
    (ev,) = events_from_codex_line(failed, 4.0)
    assert ev["kind"] == "result" and ev["is_error"] and "quota" in ev["text"]
    err = json.dumps({"type": "item.completed", "item": {"id": "e", "type": "error", "message": "cfg"}})
    (ev,) = events_from_codex_line(err, 0.5)
    assert ev["kind"] == "note" and ev["note"] == "host_error"


def test_usage_is_counted_once_per_message_id():
    """Claude Code emits one assistant line per content block, each with the
    whole message's usage under the same message id (secretary run 1: every
    usage event came in identical pairs — the sum was double)."""
    def line(mid, blocks):
        return json.dumps({"type": "assistant", "message": {"id": mid, "content": blocks,
                           "usage": {"input_tokens": 2, "output_tokens": 8,
                                     "cache_read_input_tokens": 11266, "cache_creation_input_tokens": 10387}}})
    evs = events_from_claude_line(line("msg_1", [{"type": "text", "text": "a"}]), 1.0)
    evs += events_from_claude_line(line("msg_1", [{"type": "tool_use", "id": "t", "name": "Read", "input": {}}]), 1.0)
    evs += events_from_claude_line(line("msg_2", [{"type": "text", "text": "b"}]), 2.0)
    assert sum(1 for e in evs if e["kind"] == "usage") == 3
    tot = total_tokens(evs)
    assert tot["calls"] == 2 and tot["cache_read"] == 2 * 11266 and tot["fresh"] == 2 * (2 + 8 + 10387)
    # events without an id (another host's stream) are never collapsed
    anon = [{"kind": "usage", "input": 1, "output": 1, "cache_read": 0, "cache_create": 0}] * 3
    assert total_tokens(anon)["calls"] == 3


def test_host_session_total_is_read_from_the_result_event():
    from mdp_agent.events import host_total_tokens

    claude = json.dumps({"type": "result", "subtype": "success", "is_error": False, "num_turns": 2,
                         "total_cost_usd": 0.2, "duration_ms": 5, "session_id": "s", "result": "ok",
                         "usage": {"input_tokens": 34, "output_tokens": 83,
                                   "cache_read_input_tokens": 38717, "cache_creation_input_tokens": 10456}})
    tot = host_total_tokens(events_from_claude_line(claude, 1.0))
    assert tot == {"input": 34, "output": 83, "cache_read": 38717, "cache_create": 10456,
                   "fresh": 10573, "total": 49290}
    codex = json.dumps({"type": "turn.completed", "usage": {"input_tokens": 50, "cached_input_tokens": 20,
                        "cache_write_input_tokens": 5, "output_tokens": 7}})
    assert host_total_tokens(events_from_codex_line(codex, 1.0))["total"] == 62
    assert host_total_tokens([]) is None


def test_manifest_cross_checks_sum_against_host_total(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "stall_file")  # the fake's result event carries no usage
    _, run_dir = _run(b, tmp_path / "runs")
    m = _manifest(run_dir)
    assert m["tokens_host"] is None and m["tokens"]["total"] == 120
    assert not any("token accounting" in w for w in m["warnings"])


def test_claude_result_records_denials():
    line = json.dumps({"type": "result", "subtype": "success", "is_error": False, "num_turns": 2,
                       "total_cost_usd": 0.1, "duration_ms": 5, "session_id": "s", "result": "ok",
                       "usage": {}, "terminal_reason": "completed",
                       "permission_denials": [{"tool_name": "Bash", "tool_input": {"command": "rm"}}]})
    evs = events_from_claude_line(line, 1.0)
    assert [e["kind"] for e in evs] == ["result", "note"]
    assert evs[0]["permission_denials"] == 1 and "rm" in evs[1]["detail"]


def test_gate_detection_from_shell_command():
    assert gate_from_command("$P -m mdp_stage tiny --for solve") == ("tiny", "solve")
    assert gate_from_command("python -m mdp_stage tiny/") == ("tiny/", "table")
    assert gate_from_command("python -m mdp_ir tiny/tiny_schema.json") is None


def test_stage_table_call_is_a_named_gate_that_opens_no_op(bundle_dir, tmp_path):
    """secretary run 2 (vanda): a bare `mdp_stage <dir>` call showed up as a
    gate with op None in progress.json — it is the stage table."""
    job = json.loads((bundle_dir / "job.json").read_text())
    job["brain"]["argv"][-1] = "table"
    (bundle_dir / "job.json").write_text(json.dumps(job))
    _, run_dir = _run(load_bundle(bundle_dir), tmp_path / "runs")
    prog = json.loads((run_dir / "progress.json").read_text())
    assert [g["op"] for g in prog["gates"]] == ["build", "table"]
    stages = [e["stage"] for e in _events(run_dir) if e["kind"] in ("gate", "tool_call")]
    assert stages == ["build", "build", "build"]  # the table did not move the stage
    assert row_for(run_dir)["gate_calls"] == 1


def test_stream_line_normalization():
    line = json.dumps({"type": "assistant", "message": {
        "content": [{"type": "tool_use", "id": "x", "name": "Bash",
                     "input": {"command": "python -m mdp_stage tiny --for build"}}],
        "usage": {"input_tokens": 5, "output_tokens": 1, "cache_read_input_tokens": 7}}})
    evs = events_from_claude_line(line, 1.5)
    assert [e["kind"] for e in evs] == ["gate", "usage"]
    assert evs[0]["op"] == "build" and evs[0]["t"] == 1.5
    assert total_tokens(evs)["total"] == 13 and total_tokens(evs)["fresh"] == 6
    assert events_from_claude_line("not json", 0) == []


# -- report + CLI -----------------------------------------------------------


def test_report_row_and_tsv(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "stall_file")
    _, run_dir = _run(b, tmp_path / "runs", run_id="rep")
    row = row_for(run_dir)
    assert row["run_id"] == "rep" and row["status"] == "stall" and row["host"] == "command"
    assert row["gate_calls"] == 1 and row["t_build"] is not None and row["t_solve"] is None
    assert "target scenario" in row["stall"] and row["model"] == "fake-1"
    text = tsv([row])
    header, line = text.splitlines()
    assert header.split("\t") == COLUMNS and len(line.split("\t")) == len(COLUMNS)


def test_cli_check_and_bad_bundle(bundle_dir, tmp_path, capsys):
    assert cli_main(["check", str(bundle_dir), "--prompt"]) == 0
    out = capsys.readouterr().out
    assert "bundle OK: tiny" in out and "/auto-mdp-solver:mdp-solver tiny" in out
    assert cli_main(["check", str(tmp_path)]) == EXIT_BUNDLE


def test_cli_run_writes_report(bundle_dir, tmp_path, capsys):
    _set_mode(bundle_dir, "stall_file")
    code = cli_main(["run", str(bundle_dir), "--out", str(tmp_path / "runs"), "--run-id", "c1",
                     "--skip-preflight"])
    assert code == EXIT_STALL
    assert (tmp_path / "runs" / "c1" / "report.tsv").is_file()
    assert cli_main(["report", str(tmp_path / "runs" / "c1")]) == 0


def test_host_total_sums_every_result_event_and_turn_ends_are_counted(bundle_dir, tmp_path):
    from mdp_agent.events import relaunch_count, training_launches

    b = _set_mode(bundle_dir, "turns")
    _, run_dir = _run(b, tmp_path / "runs")
    m = _manifest(run_dir)
    # the lean secretary run: 22 result events, the last holding 4.6 M of 27.9 M
    assert m["tokens_host"]["cache_read"] == 4000 and m["tokens_host"]["input"] == 11
    assert m["cost_usd"] == 1.5                        # cumulative in the host's events: the last one
    assert m["num_turns"] == 9 and m["turn_ends"] == 2  # per turn in the host's events: the sum
    assert m["relaunches"] == 1
    assert m["training_launches"] == ["tiny_ppo_train.py -s standard --seed 42 --tag L1"] * 2
    assert m["compactions"] == [{"t": m["compactions"][0]["t"], "pre_tokens": 120416, "post_tokens": 13417}]
    (c,) = [e for e in _events(run_dir) if e["kind"] == "compaction"]
    assert c["trigger"] == "auto" and c["dropped_total"] == 106999
    assert not any("token accounting" in w for w in m["warnings"])
    row = row_for(run_dir)
    assert (row["turns"], row["turn_ends"], row["relaunches"], row["compactions"]) == (9, 2, 1, 1)
    assert row["tokens_cache_read"] == 4000
    # the normalized launch: wrappers and redirections dropped, arguments kept;
    # a train script named as an argument of another program is not a launch
    evs = [{"kind": "tool_call", "command": c} for c in (
        "cd s; export OMP_NUM_THREADS=1\n$P s_ppo_train.py -s standard --seed 42 > a.log 2>&1 &\n"
        "sleep 2; $P s_ppo_train.py -s standard --seed 43 > b.log 2>&1 &",
        "time ($P s_ppo_train.py --total_timesteps 40960 --outdir scratch/speed > /tmp/speed.log 2>&1)",
        "nohup setsid $P s_ppo_train.py -s standard --seed 42 >> a.log 2>&1 &",
        "rg -n 'x' /opt/inv_single_ppo_train.py | sed -n '1,160p'",
        # the baseline run's three L1 seeds: one loop, counted once
        "for s in 1 2 3; do $P s_ppo_train.py --seed $s > scratch/train_L1_s$s.log 2>&1 & done\nwait",
        "if [ -f x ]; then timeout 60 $P s_ppo_train.py --seed 9 > z.log; fi",
    )]
    assert training_launches(evs) == ["s_ppo_train.py -s standard --seed 42", "s_ppo_train.py -s standard --seed 43",
                                      "s_ppo_train.py --total_timesteps 40960 --outdir scratch/speed",
                                      "s_ppo_train.py -s standard --seed 42",
                                      "s_ppo_train.py --seed $s", "s_ppo_train.py --seed 9"]
    assert relaunch_count(evs) == 1


def test_prompt_names_the_training_mechanism_and_limit_per_host(bundle_dir):
    b = load_bundle(bundle_dir)
    b.caps.compute_preapproved_s = 7200.0
    b.brain.host = "claude"
    prompt = run_mod.compose_prompt(b, "s")
    assert "run_in_background: true" in prompt and "7,200,000 ms" in prompt and "at least 2h" in prompt
    assert "ten minutes" in prompt and "do not end your turn" in prompt and "until" in prompt
    assert "background job of the host" not in prompt
    b.brain.host = "codex"
    prompt = run_mod.compose_prompt(b, "s")
    assert "nohup" in prompt and "allow 2h" in prompt and "run_in_background" not in prompt
    b.brain.host = "command"
    b.caps.compute_preapproved_s = None
    assert "at least 20s" in run_mod.compose_prompt(b, "s")  # falls back to the walltime


def test_effort_is_marked_unreported_when_the_host_says_nothing(bundle_dir, tmp_path):
    # Claude Code's init and result events carry no effort field
    _, run_dir = _run(_set_mode(bundle_dir, "clean"), tmp_path / "runs")
    m = _manifest(run_dir)
    assert m["effort_reported"] is None and m["effort_source"] == "not reported by host"
    assert row_for(run_dir)["effort_reported"] == "not reported by host"
    assert not any("effort not applied" in w for w in m["warnings"])
