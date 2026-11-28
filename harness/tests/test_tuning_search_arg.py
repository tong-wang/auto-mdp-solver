"""Study-declared search axes (upstream #109).

The gap this locks shut: a study could hold a tier-3 train-script argument at
one value (``--train-arg``) but could never search it. A campaign that had
measured such a lever (the 2048 advantage-normalization scope, whose effect
depends on a family knob the study was searching) had to split it across one
study per value. Then each study's sampler is blind to the other's trials, the
budget split between the values is fixed in advance, and the joint surface is a
hand-made join of two records.

``--search-arg DEST=A,B,…`` declares a categorical axis for one study. These
tests follow the issue's regression list: the axis is named as study-declared,
every trial carries its draw, the launch refuses what the parser or the
space refuses, a joining worker is held to the record, a reference names the
axis, and a study that declares none draws exactly what it drew before.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import optuna
import pytest

from mdp_tuning import axes, pool
from mdp_tuning.__main__ import (
    check_declared_on_resume, check_overrides, derive_finals, make_trial,
    parse_args, reference_trials, resolve_bounds, resolve_tunable,
    sample_kwargs_for,
)
from mdp_tuning.driver import load_domain
from mdp_tuning.spaces import (
    PPO_KNOBS, PPO_PARAM_NAMES, SPACES, ppo_bounds, sample_ppo,
)

optuna.logging.set_verbosity(logging.ERROR)


TRAIN = '''\
import argparse, json
from pathlib import Path

_L1_DERIVED = {"learning_rate": 3e-4, "lr_final": 3e-5, "n_steps": 1024,
               "batch_size": 256, "n_epochs": 2, "clip_init": 0.2,
               "clip_final": 0.05, "target_kl": 0.02}


def _build_arg_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario_name", default="simple")
    p.add_argument("--total_timesteps", type=int, default=1000)
    p.add_argument("--outdir", default="results")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--n-envs", dest="n_envs", type=int, default=4)
    for k, v in _L1_DERIVED.items():
        p.add_argument(f"--{k}", type=type(v), default=v)
    # tier-3 arguments of this one problem
    p.add_argument("--foo", choices=["a", "b"], default="a")
    p.add_argument("--observation_mode", choices=["flat", "grid"], default="flat")
    p.add_argument("--width", type=int, default=2)
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--rollout-scale", dest="rollout_scale", action="store_true")
    p.add_argument("--keep", action="store_true", default=True)
    p.add_argument("--opt", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--layers", nargs="+", type=int, default=[1])
    p.add_argument("--as-bool", dest="as_bool", type=bool, default=False)
    p.add_argument("--net_depth", type=int, default=2)
    return p


if __name__ == "__main__":
    a = _build_arg_parser().parse_args()
    out = Path(a.outdir)
    (out / "received.json").write_text(json.dumps(vars(a)))
    run = out / a.scenario_name / "PPO_stub"
    run.mkdir(parents=True, exist_ok=True)
    (run / f"{a.scenario_name}_ppo_args.txt").write_text("stub\\n")
    (run / f"{a.scenario_name}_ppo.zip").write_text("{}")
'''

EVAL = '''\
import argparse, json
from pathlib import Path


def _build_arg_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", dest="model_path")
    p.add_argument("--outfile")
    p.add_argument("--n-seeds", dest="n_seeds", type=int, default=10)
    p.add_argument("--scenario_name", default="simple")
    p.add_argument("--observation_mode", default="flat")
    return p


if __name__ == "__main__":
    a = _build_arg_parser().parse_args()
    Path(a.outfile + ".json").write_text(json.dumps(vars(a)))
    Path(a.outfile).write_text("score_mean\\n1.0\\n")
'''


@pytest.fixture(scope="module")
def domain(tmp_path_factory) -> Path:
    dom = tmp_path_factory.mktemp("sax") / "sax"
    dom.mkdir()
    for part in ("gym", "mdp", "scenarios"):
        (dom / f"sax_{part}.py").write_text("")
    (dom / "sax_ppo_train.py").write_text(TRAIN)
    (dom / "sax_ppo_eval.py").write_text(EVAL)
    return dom


@pytest.fixture(scope="module")
def scripts(domain):
    return load_domain(domain)


def _tune(domain: Path, *argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "mdp_tuning", str(domain), *argv],
                          capture_output=True, text=True, timeout=120)


def _args(*argv: str):
    return parse_args(["d", "--train-arg", "n_steps=1024", *argv])


# --- 1. named as study-declared ------------------------------------------------

def test_show_space_names_the_axis_as_study_declared(domain) -> None:
    proc = _tune(domain, "--train-arg", "n_steps=1024",
                 "--search-arg", "foo=b,a", "--show-space")
    out = proc.stdout
    assert proc.returncode == 0, proc.stderr
    tunable = next(line for line in out.splitlines() if line.startswith("tunable"))
    assert tunable.endswith("foo [study-declared]"), tunable
    assert "foo {a, b}  STUDY-DECLARED" in out, out
    assert ("DECLARED   foo {a, b} — study-declared (tier 3: the escalation "
            "entry tags its layer)") in out
    # trial 0 is the derivation on the axis too
    trial0 = next(line for line in out.splitlines() if line.startswith("trial 0"))
    assert "foo=a" in trial0, trial0


def test_show_space_warns_of_an_axis_the_launch_would_refuse(domain) -> None:
    out = _tune(domain, "--train-arg", "n_steps=1024",
                "--search-arg", "width=4,8", "--show-space").stdout
    assert ("WARNING: the launch refuses this — --search-arg width: trial 0 is "
            "the derivation, and its width=2 (the parser default) is not on "
            "the axis {4, 8}") in out, out


# --- 2. every trial carries its draw -------------------------------------------

def test_every_trial_carries_the_axis_on_its_command_and_its_record(domain, tmp_path) -> None:
    url = f"sqlite:///{tmp_path / 'studies.db'}"
    proc = _tune(domain, "--storage", url, "--study-name", "carry",
                 "--max-trials", "3", "--total-timesteps", "10",
                 "--eval-seeds", "1", "--train-arg", "n_steps=1024",
                 "--search-arg", "foo=b,a",
                 "--search-arg", "observation_mode=grid,flat",
                 "--enqueue", "learning_rate=0.0003,n_epochs=2,foo=b,"
                              "observation_mode=grid")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    # the launch banner names it
    assert "DECLARED   foo {a, b}" in proc.stdout
    assert "DECLARED   observation_mode {flat, grid}" in proc.stdout
    study = optuna.load_study(study_name="carry", storage=url)
    record = study.user_attrs[pool.RECORD_ATTR]
    # recorded in the parser's own reading, sorted, whatever order was given
    assert record["search_arg"] == ["foo=a,b", "observation_mode=flat,grid"]
    assert record["version"] == 3
    assert len(study.trials) == 3
    seen = []
    for t in study.trials:
        assert t.state == optuna.trial.TrialState.COMPLETE, t.user_attrs
        trial_dir = domain / "results" / "tuning" / "carry" / f"trial_{t.number:04d}"
        got = json.loads((trial_dir / "received.json").read_text())
        ev = json.loads((trial_dir / "eval.tsv.json").read_text())
        assert got["foo"] == t.params["foo"]
        assert got["observation_mode"] == t.params["observation_mode"]
        # the eval script scores the observation mode the policy trained on
        assert ev["observation_mode"] == got["observation_mode"]
        assert t.user_attrs["space_overrides"]["search_arg"] == record["search_arg"]
        assert f"'foo': '{got['foo']}'" in t.user_attrs["cfg"]
        seen.append((got["foo"], got["observation_mode"]))
    # trial 0 = the derivation, trial 1 = the reference
    assert seen[0] == ("a", "flat") and seen[1] == ("b", "grid")
    assert study.trials[1].user_attrs["reference"].endswith("observation_mode=grid")

    # 4. a joining worker is held to the record: another list is refused ...
    proc = _tune(domain, "--storage", url, "--study-name", "carry",
                 "--search-arg", "foo=a,b")
    assert proc.returncode != 0
    assert "search_arg" in proc.stdout + proc.stderr
    # ... the same axis in other words is not
    proc = _tune(domain, "--storage", url, "--study-name", "carry",
                 "--search-arg", "observation_mode=grid,flat",
                 "--search-arg", "foo=b,a")
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "no joined study has budget left" in proc.stdout


def test_a_boolean_flag_is_drawn_bare_or_left_off(scripts) -> None:
    """A store_true flag: True is the bare flag, False is the script's
    default, so nothing goes on the command line."""
    from mdp_tuning.driver import build_cmd
    axis = axes.declared_axes(scripts, ["rollout_scale=on,off"])
    assert axis == {"rollout_scale": (False, True)}
    assert axes.canonical_search_args(axis) == ["rollout_scale=false,true"]
    on = build_cmd(scripts.train_script, scripts.train_args, {"rollout_scale": True})
    off = build_cmd(scripts.train_script, scripts.train_args, {"rollout_scale": False})
    assert on[-1] == "--rollout-scale" and off[-1] == str(scripts.train_script)
    # BooleanOptionalAction: both forms exist
    assert axes.declared_axes(scripts, ["opt=true,false"]) == {"opt": (False, True)}


# --- 3. what the launch refuses --------------------------------------------------

@pytest.mark.parametrize("argv, match", [
    (["--search-arg", "n_epochs=1,2"], "knob of the ppo space"),
    (["--search-arg", "lr_final=0.1,1"], "use --derive|Change its ratio with --derive"),
    (["--search-arg", "net_depth=2,3"], "draws a parameter of its own"),
    (["--search-arg", "seed=1,2"], "replicates, not a lever"),
    (["--search-arg", "n_envs=4,8"], "structural"),
    (["--search-arg", "tag=a,b"], "ledger address"),
    (["--train-arg", "foo=a", "--search-arg", "foo=a,b"], "--train-arg also names foo"),
    (["--search-arg", "foo=a"], "a pin, not a search"),
    (["--search-arg", "foo=a,a"], "listed twice"),
    (["--search-arg", "foo=a,b", "--search-arg", "foo=a,b"], "given twice"),
    (["--search-arg", "foo"], "DEST=A,B"),
    (["--search-arg", "foo=a,"], "DEST=A,B"),
])
def test_the_command_line_refuses(argv, match, capsys) -> None:
    with pytest.raises(SystemExit):
        parse_args(["d", *argv])
    import re
    assert re.search(match, capsys.readouterr().err), match


@pytest.mark.parametrize("spec, match", [
    ("nope=a,b", "has no dest 'nope'"),
    ("foo=a,c", r"takes \['a', 'b'\], got 'c'"),
    ("width=2,two", "does not take 'two'"),
    ("width=2,2.0", "does not take '2.0'"),
    ("scale=1e-3,0.001", "one value once"),
    ("layers=1,2", "takes a list"),
    ("keep=true,false", "unreachable"),
    ("as_bool=1,0", "type=bool"),
    ("rollout_scale=yes,maybe", "true/false"),
])
def test_the_script_s_parser_refuses(scripts, spec, match) -> None:
    with pytest.raises(SystemExit, match=match):
        axes.declared_axes(scripts, [spec])


def test_an_axis_without_the_derivation_on_it_fails_the_launch(scripts) -> None:
    """Trial 0 is the derivation, and a one-token value has no neighbour to
    round to. With --no-warm-start trial 0 is not the derivation, so the axis
    need not hold it."""
    args = _args("--search-arg", "width=4,8")
    bounds = resolve_bounds(scripts, args)
    with pytest.raises(SystemExit, match="width=2 .the parser default. is not on"):
        check_overrides(scripts, args, {"n_steps": "1024"}, bounds)
    args = _args("--search-arg", "width=4,8", "--no-warm-start")
    check_overrides(scripts, args, {"n_steps": "1024"}, resolve_bounds(scripts, args))
    # _L1_DERIVED is the derivation where it lists the dest
    from dataclasses import replace
    derived = replace(scripts, l1_derived={**scripts.l1_derived, "width": 4})
    args = _args("--search-arg", "width=4,8")
    check_overrides(derived, args, {"n_steps": "1024"}, resolve_bounds(derived, args))


def test_a_launch_with_a_refused_axis_fails_before_any_trial(domain, tmp_path) -> None:
    url = f"sqlite:///{tmp_path / 'studies.db'}"
    proc = _tune(domain, "--storage", url, "--study-name", "bad",
                 "--max-trials", "2", "--train-arg", "n_steps=1024",
                 "--search-arg", "foo=a,c")
    assert proc.returncode != 0
    assert "takes ['a', 'b'], got 'c'" in proc.stdout + proc.stderr
    assert not (domain / "results" / "tuning" / "bad").exists()


# --- the spelling a study records -----------------------------------------------

def test_the_recorded_spelling_is_the_parser_s_reading(scripts) -> None:
    a = axes.canonical_search_args(axes.declared_axes(
        scripts, ["width=8,2,4", "scale=1e-1,5e-1"]))
    b = axes.canonical_search_args(axes.declared_axes(
        scripts, ["scale=0.5,0.1", "width=2,4,8"]))
    assert a == b == ["scale=0.1,0.5", "width=2,4,8"]
    # and it reads back as the same axis
    assert axes.declared_axes(scripts, a) == {"scale": (0.1, 0.5), "width": (2, 4, 8)}


def test_the_record_carries_the_axis_and_its_version(scripts) -> None:
    args = parse_args(["d", "--max-trials", "4", "--search-arg", "foo=a,b"])
    record = pool.make_record(args, "sax", "simple")
    assert record["search_arg"] == ["foo=a,b"] and record["version"] == 3
    # a study that declares no axis is written at the version before, so a
    # worker from the release before still serves it as it was created
    plain = pool.make_record(parse_args(["d", "--max-trials", "4"]), "sax", "simple")
    assert plain["version"] == 2 and plain["search_arg"] == []
    # a version-2 record reads as a study with no axis, and a worker cannot
    # add one to it
    plain.pop("search_arg")
    assert pool.apply_record(parse_args(["d"]), plain).search_arg == []
    late = parse_args(["d", "--search-arg", "foo=a,b"])
    assert [d.split(":")[0] for d in pool.record_mismatches(late, plain)] == ["search_arg"]


def test_a_record_newer_than_the_worker_is_refused() -> None:
    """A worker does not refuse a field it does not know, so without this it
    would draw without the newer setting and run a second configuration
    under the study's record."""
    assert pool.unreadable({"version": pool.RECORD_VERSION}) is None
    assert pool.unreadable({}) is None                      # version 1
    msg = pool.unreadable({"version": pool.RECORD_VERSION + 1})
    assert msg and "Upgrade this worker" in msg


# --- 5. references name the axis --------------------------------------------------

def test_a_reference_names_the_axis_and_sits_exactly_on_it(scripts) -> None:
    pins = {"n_steps": "1024"}

    def refs(spec):
        args = _args("--search-arg", "width=2,4", "--enqueue", spec)
        return reference_trials(scripts, args, resolve_bounds(scripts, args), pins)

    with pytest.raises(SystemExit, match="does not name width"):
        refs("learning_rate=0.0003,n_epochs=2")
    with pytest.raises(SystemExit, match="width=8 is not on the declared axis"):
        refs("learning_rate=0.0003,n_epochs=2,width=8")
    with pytest.raises(SystemExit, match="does not take"):
        refs("learning_rate=0.0003,n_epochs=2,width=wide")
    ((params, cfg, _),) = refs("learning_rate=0.0003,n_epochs=2,width=4")
    assert params["width"] == 4 and cfg["width"] == 4
    assert cfg["learning_rate"] == 3e-4 and cfg["n_epochs"] == 2


# --- 6. a study that declares none draws as before ---------------------------------

def test_a_study_without_an_axis_draws_what_it_drew_before(scripts) -> None:
    """The draw a trial makes is the family sampler and its derived finals,
    the body it had before #109, with nothing drawn after it. Two studies on
    the same seed, one driven each way, propose the same table."""
    args = parse_args(["d", "--knobs", "all", "--train-arg", "n_steps=1024"])
    pins = {"n_steps": "1024"}
    bounds = resolve_bounds(scripts, args)
    draw, _ = make_trial(scripts, args, "simple", Path("unused"), pins, {},
                         bounds=bounds)
    tunable = resolve_tunable(scripts, args, pins)
    kw = sample_kwargs_for(scripts, args)
    space = SPACES["ppo"]

    def before(trial):
        cfg = sample_ppo(trial, tunable, **kw, bounds=bounds)
        return derive_finals(cfg, bounds, scripts, pins, space)

    tables = []
    for fn in (draw, before):
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(
            seed=7, n_startup_trials=4))
        for _ in range(8):           # past the random start, into TPE proper
            trial = study.ask()
            cfg = fn(trial)
            study.tell(trial, float(cfg["learning_rate"]))
        tables.append([t.params for t in study.trials])
    assert tables[0] == tables[1]


def test_an_axis_is_drawn_after_the_family(scripts) -> None:
    args = _args("--search-arg", "foo=a,b")
    bounds = resolve_bounds(scripts, args)
    draw, _ = make_trial(scripts, args, "simple", Path("unused"),
                         {"n_steps": "1024"}, {}, bounds=bounds)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    trial = study.ask()
    cfg = draw(trial)
    assert list(trial.params)[-1] == "foo" and cfg["foo"] in ("a", "b")


# --- the --n-trials path, which has no record --------------------------------------

def test_a_per_worker_study_resumes_only_on_its_own_axes(tmp_path) -> None:
    study = optuna.create_study(study_name="pw",
                                storage=f"sqlite:///{tmp_path / 'o.db'}")
    study.set_user_attr("space_overrides", {"search_arg": ["foo=a,b"]})
    check_declared_on_resume(study, parse_args(["d", "--search-arg", "foo=a,b"]))
    with pytest.raises(SystemExit, match="created with declared axes"):
        check_declared_on_resume(study, parse_args(["d"]))
    # a study created before #109 (no attribute) cannot gain one either
    old = optuna.create_study(study_name="old",
                              storage=f"sqlite:///{tmp_path / 'o.db'}")
    check_declared_on_resume(old, parse_args(["d"]))
    with pytest.raises(SystemExit, match="created with declared axes none"):
        check_declared_on_resume(old, parse_args(["d", "--search-arg", "foo=a,b"]))


def test_a_changed_list_is_refused_against_the_study_s_own_draws(scripts, tmp_path) -> None:
    storage = f"sqlite:///{tmp_path / 'o.db'}"
    study = optuna.create_study(study_name="s", storage=storage)
    study.optimize(lambda t: (t.suggest_categorical("width", [2, 4]), 0.0)[1],
                   n_trials=1)
    with pytest.raises(SystemExit, match="cannot draw from"):
        resolve_bounds(scripts, _args("--search-arg", "width=2,4,8"), study)
    assert resolve_bounds(scripts, _args("--search-arg", "width=4,2"),
                          study).declared == {"width": (2, 4)}


# --- the sampler's own parameter names ----------------------------------------------

def test_the_sampler_s_parameter_names_are_exactly_declared() -> None:
    """A declared axis is drawn under its dest's name, so the names the
    family sampler uses are refused. The set must be exactly what the sampler
    draws, or a new coordinate could collide with an axis unnoticed."""
    drawn: set[str] = set()
    for tier in ("core", "all"):
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
        for _ in range(40):
            trial = study.ask()
            sample_ppo(trial, set(PPO_KNOBS), tier=tier,
                       bounds=ppo_bounds(n_envs=4))
            study.tell(trial, 0.0)
            drawn |= set(trial.params)
    assert drawn == PPO_PARAM_NAMES
