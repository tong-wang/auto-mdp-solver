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

import pytest

from mdp_agent import (
    EXIT_BRAIN, EXIT_BUNDLE, EXIT_CAP, EXIT_COMPLETE, EXIT_INCOMPLETE, EXIT_STALL,
    BundleError, load_bundle, run_bundle,
)
from mdp_agent import run as run_mod
from mdp_agent.bundle import parse_duration
from mdp_agent.events import events_from_claude_line, gate_from_command, total_tokens
from mdp_agent.report import COLUMNS, row_for, tsv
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
        result()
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
    assert "at most 1 L2+ round" in prompt


# -- outcomes ---------------------------------------------------------------


def test_stall_file_is_the_result(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "stall_file")
    code, run_dir = run_bundle(b, tmp_path / "runs", run_id="r1")
    assert code == EXIT_STALL
    stall = json.loads((run_dir / "stall.json").read_text())
    assert stall["source"] == "stall_file" and "target scenario" in stall["question"]
    m = _manifest(run_dir)
    assert m["status"] == "stall" and m["exit_code"] == EXIT_STALL
    assert m["started"] <= m["ended"]


def test_ask_tool_call_is_a_stall(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "ask_tool")
    code, run_dir = run_bundle(b, tmp_path / "runs")
    assert code == EXIT_STALL
    assert json.loads((run_dir / "stall.json").read_text())["source"] == "ask_tool"


def test_manifest_exists_before_the_brain_starts(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "stall_file")
    _, run_dir = run_bundle(b, tmp_path / "runs")
    texts = [e["snippet"] for e in _events(run_dir) if e["kind"] == "text"]
    assert "manifest:running" in texts
    m = _manifest(run_dir)
    assert m["argv"][0] == sys.executable and "<prompt.md>" not in m["argv"]
    assert (run_dir / "prompt.md").is_file()
    assert m["caps"]["walltime"] == "20s" and m["variant"] == "frozen"


def test_walltime_kills_and_reports_cap(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "sleep", walltime="2s")
    code, run_dir = run_bundle(b, tmp_path / "runs")
    assert code == EXIT_CAP
    m = _manifest(run_dir)
    assert m["reason"] == "walltime" and m["stopped_by"] == "walltime"
    assert m["elapsed_s"] < 15


def test_token_cap_stops_the_brain(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "tokens", tokens=2500)
    code, run_dir = run_bundle(b, tmp_path / "runs")
    assert code == EXIT_CAP
    assert _manifest(run_dir)["reason"] == "tokens"


def test_brain_reported_turn_cap_is_a_cap(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "max_turns")
    code, run_dir = run_bundle(b, tmp_path / "runs")
    assert code == EXIT_CAP
    assert _manifest(run_dir)["reason"] == "max_turns"


def test_brain_crash_without_result(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "crash")
    code, run_dir = run_bundle(b, tmp_path / "runs")
    assert code == EXIT_BRAIN
    assert _manifest(run_dir)["brain_returncode"] == 7


def test_launcher_returns_when_the_brain_exits_even_if_a_child_holds_stdout(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "orphan", walltime="25s")
    code, run_dir = run_bundle(b, tmp_path / "runs")
    m = _manifest(run_dir)
    assert m["elapsed_s"] < 10, "waited for a grandchild's EOF instead of the brain's exit"
    assert code == EXIT_INCOMPLETE and m["stopped_by"] is None


def test_clean_end_without_package_is_incomplete(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "clean")
    code, run_dir = run_bundle(b, tmp_path / "runs")
    assert code == EXIT_INCOMPLETE
    assert (run_dir / "gate_final.txt").read_text()  # the gate's report is kept


def test_complete_when_package_gate_passes(bundle_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "is_complete", lambda d, n: (True, "stubbed PASS"))
    b = _set_mode(bundle_dir, "clean")
    code, run_dir = run_bundle(b, tmp_path / "runs")
    assert code == EXIT_COMPLETE
    m = _manifest(run_dir)
    assert m["status"] == "complete" and m["cost_usd"] == 0.5 and m["num_turns"] == 3
    assert m["tokens"]["total"] == 120


def test_run_folder_is_a_copy_not_the_bundle(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "stall_file")
    _, run_dir = run_bundle(b, tmp_path / "runs")
    assert (run_dir / "tiny" / "STALL.md").is_file()
    assert not (bundle_dir / "tiny" / "STALL.md").exists()


# -- events -----------------------------------------------------------------


def test_gate_detection_from_shell_command():
    assert gate_from_command("$P -m mdp_stage tiny --for solve") == ("tiny", "solve")
    assert gate_from_command("python -m mdp_stage tiny/") == ("tiny/", None)
    assert gate_from_command("python -m mdp_ir tiny/tiny_schema.json") is None


def test_stream_line_normalization():
    line = json.dumps({"type": "assistant", "message": {
        "content": [{"type": "tool_use", "id": "x", "name": "Bash",
                     "input": {"command": "python -m mdp_stage tiny --for build"}}],
        "usage": {"input_tokens": 5, "output_tokens": 1, "cache_read_input_tokens": 7}}})
    evs = events_from_claude_line(line, 1.5)
    assert [e["kind"] for e in evs] == ["gate", "usage"]
    assert evs[0]["op"] == "build" and evs[0]["t"] == 1.5
    assert total_tokens(evs)["total"] == 13
    assert events_from_claude_line("not json", 0) == []


# -- report + CLI -----------------------------------------------------------


def test_report_row_and_tsv(bundle_dir, tmp_path):
    b = _set_mode(bundle_dir, "stall_file")
    _, run_dir = run_bundle(b, tmp_path / "runs", run_id="rep")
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
    code = cli_main(["run", str(bundle_dir), "--out", str(tmp_path / "runs"), "--run-id", "c1"])
    assert code == EXIT_STALL
    assert (tmp_path / "runs" / "c1" / "report.tsv").is_file()
    assert cli_main(["report", str(tmp_path / "runs" / "c1")]) == 0
