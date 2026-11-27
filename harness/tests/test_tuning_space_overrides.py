"""Per-study space overrides (upstream #108) and the brake knobs (upstream #107).

The defect #108 locks in: the PPO space was literals, so a campaign whose
measured incumbent had left the default radius — minibatch 2,048, two passes,
clip 0.05, a flat schedule — could not be searched around at all, and its
warm start snapped every one of those values to the grid's edge (2 epochs to
4, 0.05 to 0.1, 2,048 to 512), so trial 0 was a different recipe from the
incumbent the study's Δ is read against. And the default space contradicted
§8.6's own batch_size row at large rollouts: rollout/8 for a 16,384-row rollout
is 2,048, and the space stopped at 512.

#107 adds what the brake rows need: n_epochs searched at core on the small
counts (10 kept, since it is the other branch of the same row), target_kl
opened at breadth with an "off" that every script can receive, and the stop's
granularity exposure-gated at all.

The ranges stay recommendations: with no override a study samples exactly the
default space. What stays a refusal does not become an override.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import optuna
import pytest
from optuna.trial import FixedTrial

from mdp_tuning import pool
from mdp_tuning.__main__ import (
    _cfg_line, derive_finals, inert_overrides, parse_args, resolve_bounds,
    step_budget, stored_choices,
)
from mdp_tuning.driver import ArgSpec, DomainScripts
from mdp_tuning.spaces import (
    OPTIONAL_KNOBS, PPO_KNOBS, PPO_TIER_BREADTH, PPO_TIER_CORE, SPACES,
    TARGET_KL_OFF, canonical_overrides, encode_ppo, parse_ppo_overrides,
    ppo_bounds, sample_ppo,
)

optuna.logging.set_verbosity(logging.ERROR)


def _overrides(*, rng=(), choices=(), derive=()):
    return parse_ppo_overrides(list(rng), list(choices), list(derive))


INCUMBENT = dict(rng=["batch_size=512,16384", "learning_rate=1e-6,3e-4"],
                 choices=["n_epochs=1,2,4,8", "clip_init=0.05,0.1,0.2"],
                 derive=["lr_final=1", "clip_final=1"])


# --- defaults unchanged -------------------------------------------------------

def test_no_override_is_the_default_space() -> None:
    b = ppo_bounds(n_envs=1)
    assert b.ranges["learning_rate"] == (1e-5, 3e-3)
    assert b.ranges["gae_lambda"] == (0.8, 0.9995)
    assert b.choices["clip_init"] == (0.1, 0.2, 0.3, 0.4)
    assert b.derived == SPACES["ppo"].derived
    assert not b.overridden and not b.kept
    # one rollout of 4096 x 1 env: rollout/8 is 512, the old literal
    assert b.ranges["batch_size"] == (32, 512)


def test_batch_size_tops_out_at_rollout_over_8() -> None:
    """§8.6's own band is rollout/32 … rollout/8. For the largest rollout the
    space samples at the default n_envs=4 (4 x 4096 = 16,384 rows) that band
    is 512 … 2,048, and the old literal top of 512 was its bottom edge."""
    assert ppo_bounds(n_envs=4).ranges["batch_size"] == (32, 2048)
    # n_steps not searched: the rollout every trial runs
    assert ppo_bounds(n_envs=4, n_steps_fixed=8192).ranges["batch_size"] == (32, 4096)
    # never below the old literal, so a small rollout loses nothing
    assert ppo_bounds(n_envs=1, n_steps_fixed=256).ranges["batch_size"] == (32, 512)
    # an n_steps override moves the rollout the default follows
    b = ppo_bounds(n_envs=4, overrides=_overrides(rng=["n_steps=256,16384"]))
    assert b.ranges["batch_size"] == (32, 8192)


def test_a_minibatch_is_still_capped_at_its_trials_rollout() -> None:
    b = ppo_bounds(n_envs=1, n_steps_fixed=256,
                   overrides=_overrides(rng=["batch_size=64,4096"]))
    cfg = sample_ppo(FixedTrial({"log2_batch_size": 12}), {"batch_size"},
                     n_envs=1, n_steps_fixed=256, bounds=b)
    assert cfg["batch_size"] == 256


# --- the three flags ------------------------------------------------------------

def test_an_override_moves_what_the_study_samples() -> None:
    b = ppo_bounds(n_envs=4, overrides=_overrides(**INCUMBENT))
    cfg = sample_ppo(FixedTrial({"log2_batch_size": 11, "log2_n_steps": 12,
                                 "n_epochs": 8, "clip_init": 0.05,
                                 "learning_rate": 1e-6}),
                     {"batch_size", "n_steps", "n_epochs", "clip_init",
                      "learning_rate"}, n_envs=4, bounds=b)
    assert cfg == {"batch_size": 2048, "n_steps": 4096, "n_epochs": 8,
                   "clip_init": 0.05, "learning_rate": 1e-6}
    assert set(b.overridden) == {"batch_size", "learning_rate", "n_epochs",
                                 "clip_init", "lr_final", "clip_final"}
    # what every report names: the default the study would otherwise have had
    assert b.overridden["batch_size"] == ((32, 2048), (512, 16384))


def test_the_incumbent_is_trial_0_exactly_once_the_space_contains_it() -> None:
    """The #108 regression in miniature: under the defaults each of these sits
    at or past the grid's edge and snaps; under the study's overrides none
    does, so trial 0 is the incumbent, not its nearest default neighbour."""
    incumbent = {"batch_size": 2048, "n_epochs": 2, "clip_init": 0.05,
                 "learning_rate": 8.6e-5}
    _, skipped, snapped = encode_ppo(dict(incumbent), n_envs=1)
    assert not skipped
    assert "n_epochs" not in snapped              # 2 is in the default list now
    assert snapped["clip_init"] == (0.05, 0.1)
    assert snapped["batch_size"] == (2048, 512)
    b = ppo_bounds(n_envs=4, overrides=_overrides(**INCUMBENT))
    params, skipped, snapped = encode_ppo(dict(incumbent), n_envs=4, bounds=b)
    assert not skipped and not snapped, snapped
    cfg = sample_ppo(FixedTrial(params), set(incumbent), n_envs=4, bounds=b)
    assert cfg == incumbent


def test_derive_1_holds_the_schedule_flat() -> None:
    b = ppo_bounds(overrides=_overrides(derive=["lr_final=1", "clip_final=0.5"]))
    scripts = _scripts({"learning_rate": 3e-4, "lr_final": 3e-5,
                        "clip_init": 0.2, "clip_final": 0.05})
    cfg = derive_finals({"learning_rate": 2e-4, "clip_init": 0.1}, b, scripts,
                        {}, SPACES["ppo"])
    assert cfg["lr_final"] == 2e-4 and cfg["clip_final"] == 0.05
    # the default ratios when nothing is overridden
    cfg = derive_finals({"learning_rate": 2e-4}, ppo_bounds(), scripts, {},
                        SPACES["ppo"])
    assert cfg["lr_final"] == pytest.approx(2e-5)


@pytest.mark.parametrize("rng, choices, derive, match", [
    (["batch_size=500,16384"], [], [], "power of two"),
    (["learning_rate=3e-4,1e-6"], [], [], "LO must be below HI"),
    (["learning_rate=3e-4,3e-4"], [], [], "a pin"),
    (["learning_rate=0,3e-4"], [], [], "LO > 0"),
    (["gae_lambda=0.9,1.0"], [], [], "0 < LO < HI < 1"),
    (["gamma=0.9,0.99"], [], [], "beta"),
    (["n_epochs=1,4"], [], [], "use --choices"),
    ([], ["learning_rate=1e-4,3e-4"], [], "use --range"),
    ([], ["n_epochs=2"], [], "a pin"),
    ([], ["n_epochs=2,2,4"], [], "twice"),
    ([], ["n_epochs=1.5,2"], [], "integer"),
    ([], ["target_kl=0,0.02"], [], "'off'"),
    ([], ["kl_stop=epoch,rollout"], [], "kl_stop takes"),
    ([], [], ["lr_final=2"], r"\(0, 1\]"),
    ([], [], ["lr_final=0"], r"\(0, 1\]"),
    ([], [], ["n_epochs=1"], "not a derived dest"),
    (["learning_rate=1e-6,1e-4", "learning_rate=1e-5,1e-3"], [], [], "twice"),
])
def test_what_an_override_refuses(rng, choices, derive, match) -> None:
    """The refusals that are signals stay refusals: γ > β, an inverted
    schedule. The rest guard against an override that would not mean what it
    says (a one-point range is a pin, a non-power-of-two is off the axis)."""
    with pytest.raises(ValueError, match=match):
        parse_ppo_overrides(rng, choices, derive)


def test_the_recorded_spelling_is_canonical() -> None:
    """A joining worker is compared against the record, so two launches that
    ask for the same space in different words must record the same thing —
    and the record is parsed back into the space a worker draws from."""
    a = canonical_overrides(_overrides(rng=["batch_size=5.12e2,16384"],
                                       choices=["n_epochs=4,1,2", "target_kl=off,0.02"],
                                       derive=["lr_final=1.0"]))
    b = canonical_overrides(_overrides(rng=["batch_size=512,16384"],
                                       choices=["n_epochs=1,2,4", "target_kl=0.02,off"],
                                       derive=["lr_final=1"]))
    assert a == b == {"range": ["batch_size=512,16384"],
                      "choices": ["n_epochs=1,2,4", "target_kl=0.02,off"],
                      "derive": ["lr_final=1.0"]}
    reparsed = parse_ppo_overrides(a["range"], a["choices"], a["derive"])
    assert reparsed["choices"]["target_kl"] == (0.02, TARGET_KL_OFF)
    assert reparsed["range"]["batch_size"] == (512, 16384)
    # an exact float survives the round trip
    lr = canonical_overrides(_overrides(rng=["learning_rate=3.4567891e-6,3e-4"]))
    assert parse_ppo_overrides(lr["range"], [], [])["range"]["learning_rate"][0] \
        == 3.4567891e-6


def test_parse_args_canonicalizes_and_refuses_at_the_command_line() -> None:
    args = parse_args(["d", "--range", "batch_size=5.12e2,16384",
                       "--choices", "n_epochs=4,1"])
    assert args.range == ["batch_size=512,16384"] and args.choices == ["n_epochs=1,4"]
    assert {"range", "choices"} <= args.explicit and "derive" not in args.explicit
    with pytest.raises(SystemExit):
        parse_args(["d", "--derive", "lr_final=3"])


# --- recorded like every other study setting ------------------------------------

def test_the_overrides_ride_on_the_record() -> None:
    args = parse_args(["d", "--max-trials", "4", "--range", "batch_size=512,4096",
                       "--derive", "lr_final=1"])
    record = pool.make_record(args, "d", "simple")
    assert record["range"] == ["batch_size=512,4096"]
    assert record["derive"] == ["lr_final=1.0"] and record["choices"] == []
    joined = pool.apply_record(parse_args(["d"]), record)
    assert joined.range == ["batch_size=512,4096"]
    # a later worker refuses a flag that contradicts it
    other = parse_args(["d", "--range", "batch_size=512,2048"])
    assert [d.split(":")[0] for d in pool.record_mismatches(other, record)] == ["range"]
    assert pool.record_mismatches(parse_args(["d"]), record) == []


def test_a_record_written_before_the_overrides_reads_as_none() -> None:
    """Version-1 records have no override fields. They read as a study created
    with none — which is what it was — and a worker cannot add one to it."""
    record = pool.make_record(parse_args(["d", "--max-trials", "4"]), "d", "simple")
    for f in ("range", "choices", "derive"):
        record.pop(f)
    joined = pool.apply_record(parse_args(["d"]), record)
    assert (joined.range, joined.choices, joined.derive) == ([], [], [])
    late = parse_args(["d", "--choices", "n_epochs=1,2"])
    assert [d.split(":")[0] for d in pool.record_mismatches(late, record)] == ["choices"]


# --- a study's own categorical lists --------------------------------------------

def _scripts(defaults: dict, derived: dict | None = None) -> DomainScripts:
    return DomainScripts(
        prefix="d", directory=Path("."), algo="ppo",
        train_script=Path("d_ppo_train.py"), eval_script=Path("d_ppo_eval.py"),
        train_args={k: ArgSpec(flag=f"--{k}", multi=isinstance(v, (list, tuple)),
                               default=v) for k, v in defaults.items()},
        eval_args={}, l1_derived=derived or {})


def _old_study(tmp_path) -> optuna.Study:
    """A study an earlier mdp_tuning drew n_epochs for, on its [4, 10, 20]."""
    storage = f"sqlite:///{tmp_path / 'optuna.db'}"
    study = optuna.create_study(study_name="s", storage=storage)
    study.optimize(lambda t: (t.suggest_categorical("n_epochs", [4, 10, 20]), 0.0)[1],
                   n_trials=2)
    return optuna.create_study(study_name="s", storage=storage, load_if_exists=True)


def test_a_study_resumes_on_the_list_it_was_drawn_on(tmp_path) -> None:
    """#107 changes n_epochs' default list. optuna refuses a categorical whose
    choices change within a study, on the first suggest — so a study resumed
    after the upgrade would fail every trial. It keeps its own list instead,
    and the reports say so."""
    study = _old_study(tmp_path)
    assert stored_choices(study) == {"n_epochs": (4, 10, 20)}
    scripts = _scripts({"n_epochs": 10})
    args = parse_args(["d"])
    bounds = resolve_bounds(scripts, args, study)
    assert bounds.choices["n_epochs"] == (4, 10, 20)
    assert bounds.kept["n_epochs"] == ((1, 2, 3, 4, 10), (4, 10, 20))
    study.optimize(lambda t: (sample_ppo(t, {"n_epochs"}, bounds=bounds), 0.0)[1],
                   n_trials=2)
    assert len(study.trials) == 4
    assert all(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)


def test_an_override_the_study_cannot_draw_from_is_refused_before_a_trial(tmp_path) -> None:
    study = _old_study(tmp_path)
    args = parse_args(["d", "--choices", "n_epochs=1,2,4"])
    with pytest.raises(SystemExit, match="cannot draw from"):
        resolve_bounds(_scripts({"n_epochs": 10}), args, study)


# --- an override that would change nothing --------------------------------------

def test_an_override_on_a_knob_the_study_does_not_search_is_named() -> None:
    scripts = _scripts({"learning_rate": 3e-4, "n_epochs": 2, "batch_size": 256,
                        "lr_final": 3e-5})
    args = parse_args(["d", "--choices", "n_epochs=1,2", "--range",
                       "batch_size=256,4096", "--derive", "lr_final=1"])
    bounds = resolve_bounds(scripts, args)
    # core: batch_size is a breadth knob
    assert inert_overrides(scripts, args, {}, bounds) == [
        "batch_size (not searched in this study)"]
    # pinned learning_rate: the flat-schedule derive has nothing to derive from
    inert = inert_overrides(scripts, args, {"learning_rate": "1e-4"}, bounds)
    assert any(line.startswith("--derive lr_final") for line in inert)
    # --fix is the deliberate form of "not searched"
    args = parse_args(["d", "--knobs", "breadth", "--fix", "n_epochs",
                       "--choices", "n_epochs=1,2"])
    assert inert_overrides(scripts, args, {}, resolve_bounds(scripts, args)) == [
        "n_epochs (not searched in this study)"]


# --- #107: the brake knobs --------------------------------------------------------

def test_the_brake_knobs_sit_where_the_derivation_ends() -> None:
    """n_epochs is derived now, and the derived value is a real guess (core);
    target_kl interacts with the LR core searches (breadth); the stop's
    granularity is a domain's own code (all, exposure-gated)."""
    assert "n_epochs" in PPO_TIER_CORE
    assert "target_kl" in PPO_TIER_BREADTH and "target_kl" not in PPO_TIER_CORE
    assert "kl_stop" in PPO_KNOBS and "kl_stop" not in PPO_TIER_BREADTH
    assert "kl_stop" in OPTIONAL_KNOBS and "target_kl" not in OPTIONAL_KNOBS


def test_both_branches_of_the_epoch_row_are_in_the_space() -> None:
    """The small counts for a cheap simulator with a discrete policy; 10 for
    expensive rollouts or a smooth continuous one. Either derived value is
    trial 0 exactly — the space contains the centre it is searched around."""
    for derived in (2, 10):
        params, skipped, snapped = encode_ppo({"n_epochs": derived}, tier="core")
        assert not skipped and not snapped
        assert sample_ppo(FixedTrial(params), {"n_epochs"}) == {"n_epochs": derived}


def test_off_is_a_target_every_script_can_receive() -> None:
    """Scripts spell "no stop" as a negative, a zero, a None default, or not
    at all; a target the stop cannot reach is the one portable form."""
    cfg = sample_ppo(FixedTrial({"target_kl": TARGET_KL_OFF}), {"target_kl"})
    assert cfg == {"target_kl": TARGET_KL_OFF}
    assert 1.5 * 0.05 < 1.0 < 1.5 * TARGET_KL_OFF
    assert "off(1000)" in _cfg_line(cfg)


@pytest.mark.parametrize("derived, want, skipped", [
    (0.02, 0.02, False),
    (None, TARGET_KL_OFF, False),   # no stop, as a derived None means
    (1000.0, TARGET_KL_OFF, False),
    (5000.0, TARGET_KL_OFF, False),
    (0.035, 0.03, False),           # nearest on a log scale, never "off"
    (0.0, None, True),              # mab's off, inv_single's every-minibatch stop
    (-1.0, None, True),
])
def test_target_kl_encodes_the_derivation(derived, want, skipped) -> None:
    params, skip, _ = encode_ppo({"target_kl": derived})
    assert (skip == ["target_kl"]) is skipped
    assert params.get("target_kl") == want


def test_the_granularity_round_trips_or_is_refused() -> None:
    params, skipped, _ = encode_ppo({"kl_stop": "epoch"})
    assert params == {"kl_stop": "epoch"} and not skipped
    assert sample_ppo(FixedTrial(params), {"kl_stop"}) == {"kl_stop": "epoch"}
    _, skipped, _ = encode_ppo({"kl_stop": "rollout"})
    assert skipped == ["kl_stop"]


def test_the_step_budget_is_reported_beside_the_sampled_values() -> None:
    """learning_rate × n_epochs: the two levers on the displacement per
    rollout that a study searching both can confound (#107's bracket varied
    epochs at one LR and could not separate them)."""
    assert step_budget({"learning_rate": 3e-4, "n_epochs": 2}) == pytest.approx(6e-4)
    assert step_budget({"learning_rate": "1e-4", "n_epochs": "4"}) == pytest.approx(4e-4)
    assert step_budget({"learning_rate": 3e-4}) is None


# --- end to end: the #108 regression on a script on disk ---------------------------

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
    p.add_argument("--n-envs", dest="n_envs", type=int, default=4)
    for k, v in _L1_DERIVED.items():
        p.add_argument(f"--{k}", type=type(v), default=v)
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
import argparse
from pathlib import Path


def _build_arg_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", dest="model_path")
    p.add_argument("--outfile")
    p.add_argument("--n-seeds", dest="n_seeds", type=int, default=10)
    p.add_argument("--scenario_name", default="simple")
    return p


if __name__ == "__main__":
    a = _build_arg_parser().parse_args()
    Path(a.outfile).write_text("score_mean\\n1.0\\n")
'''


@pytest.fixture
def domain(tmp_path) -> Path:
    dom = tmp_path / "ovr"
    dom.mkdir()
    for part in ("gym", "mdp", "scenarios"):
        (dom / f"ovr_{part}.py").write_text("")
    (dom / "ovr_ppo_train.py").write_text(TRAIN)
    (dom / "ovr_ppo_eval.py").write_text(EVAL)
    return dom


def _tune(domain: Path, *argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "mdp_tuning", str(domain), *argv],
                          capture_output=True, text=True, timeout=120)


def test_show_space_names_the_default_top_against_the_band(domain) -> None:
    """Item 4, no training needed: a 16,384-row rollout's band tops at 2,048."""
    out = _tune(domain, "--knobs", "all", "--train-arg", "n_steps=4096",
                "--show-space").stdout
    assert "batch_size 32..2048 2^k" in out, out


def test_show_space_marks_each_override_and_prints_trial_0(domain) -> None:
    proc = _tune(domain, "--knobs", "all", "--train-arg", "n_steps=4096",
                 "--range", "batch_size=512,16384",
                 "--choices", "clip_init=0.05,0.1,0.2",
                 "--derive", "lr_final=1", "--derive", "clip_final=1",
                 "--show-space")
    out = proc.stdout
    assert proc.returncode == 0, proc.stderr
    assert "OVERRIDDEN batch_size 32..2048 -> 512..16384" in out, out
    assert "OVERRIDDEN clip_init {0.1, 0.2, 0.3, 0.4} -> {0.05, 0.1, 0.2}" in out
    assert "OVERRIDDEN lr_final x0.1 -> x1" in out
    assert "lr_final = learning_rate x 1 (flat)" in out
    # trial 0 as it will be enqueued: the derivation, on the study's space —
    # flat schedules derived, and a derived minibatch the override no longer
    # contains moved to its edge and reported, never silently
    trial0 = next(line for line in out.splitlines() if line.startswith("trial 0"))
    assert "lr_final=0.0003" in trial0 and "clip_final=0.2" in trial0
    assert "n_epochs=2" in trial0 and "batch_size=512" in trial0
    assert "L1 ROUNDED" in out and "batch_size 256->512" in out


def test_a_launch_trains_trial_0_on_the_study_s_space_and_records_it(domain, tmp_path) -> None:
    url = f"sqlite:///{tmp_path / 'studies.db'}"
    proc = _tune(domain, "--storage", url, "--study-name", "s", "--max-trials", "1",
                 "--total-timesteps", "10", "--eval-seeds", "1",
                 "--choices", "n_epochs=1,2,4,8", "--derive", "lr_final=1")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    study = optuna.load_study(study_name="s", storage=url)
    record = study.user_attrs[pool.RECORD_ATTR]
    assert record["choices"] == ["n_epochs=1,2,4,8"]
    assert record["derive"] == ["lr_final=1.0"]
    (trial,) = study.trials
    assert trial.distributions["n_epochs"].choices == (1, 2, 4, 8)
    assert trial.user_attrs["space_overrides"] == {
        "choices": ["n_epochs=1,2,4,8"], "derive": ["lr_final=1.0"]}
    assert trial.user_attrs["lr_x_n_epochs"] == pytest.approx(6e-4)
    got = json.loads((domain / "results" / "tuning" / "s" / "trial_0000"
                      / "received.json").read_text())
    assert got["n_epochs"] == 2 and got["lr_final"] == got["learning_rate"] == 3e-4
    # a later worker that asks for another space is refused, not silently joined
    proc = _tune(domain, "--storage", url, "--study-name", "s",
                 "--choices", "n_epochs=1,2")
    assert proc.returncode != 0 and "choices" in proc.stdout + proc.stderr


def test_an_inert_override_fails_the_launch(domain, tmp_path) -> None:
    url = f"sqlite:///{tmp_path / 'studies.db'}"
    proc = _tune(domain, "--storage", url, "--n-trials", "1",
                 "--total-timesteps", "10", "--eval-seeds", "1",
                 "--range", "batch_size=256,4096")          # core: not searched
    assert proc.returncode != 0
    assert "would not apply" in proc.stdout + proc.stderr


# --- reference trials (--enqueue) ---------------------------------------------------

def test_a_reference_names_its_values_and_keeps_list_commas() -> None:
    from mdp_tuning.__main__ import parse_point
    knobs = SPACES["ppo"].knobs
    assert parse_point("learning_rate=8.66065e-06,net_arch=256,256,n_epochs=2,"
                       "target_kl=off,norm_obs=false", knobs) == {
        "learning_rate": 8.66065e-06, "net_arch": (256, 256), "n_epochs": 2.0,
        "target_kl": TARGET_KL_OFF, "norm_obs": False}
    with pytest.raises(ValueError, match="not a knob"):
        parse_point("resume_from=a.zip", knobs)


def _ref_scripts() -> DomainScripts:
    return _scripts({"learning_rate": 3e-4, "lr_final": 3e-5, "n_epochs": 2,
                     "batch_size": 256, "n_steps": 1024, "n_envs": 4},
                    derived={"learning_rate": 3e-4, "lr_final": 3e-5,
                             "n_epochs": 2, "batch_size": 256, "n_steps": 1024})


@pytest.mark.parametrize("spec, match", [
    ("learning_rate=3e-5", "does not name n_epochs"),
    ("learning_rate=3e-5,n_epochs=2,batch_size=128", "does not search"),
    ("learning_rate=3e-5,n_epochs=16", "not on this study's space"),
    ("learning_rate=3e-7,n_epochs=2", "not on this study's space"),
])
def test_a_reference_is_exactly_the_configuration_it_names(spec, match) -> None:
    """Rounding suits the L1 centre, a prior; a reference is a measured
    recipe, and a rounded one is a different recipe."""
    from mdp_tuning.__main__ import reference_trials
    scripts = _ref_scripts()
    args = parse_args(["d", "--train-arg", "n_steps=1024", "--enqueue", spec])
    with pytest.raises(SystemExit, match=match):
        reference_trials(scripts, args, resolve_bounds(scripts, args),
                         {"n_steps": "1024"})


def test_an_override_is_what_puts_the_reference_on_the_space() -> None:
    from mdp_tuning.__main__ import reference_trials
    scripts = _ref_scripts()
    args = parse_args(["d", "--train-arg", "n_steps=1024",
                       "--range", "learning_rate=1e-6,3e-4",
                       "--choices", "n_epochs=1,2,4,8,16,32",
                       "--derive", "lr_final=1",
                       "--enqueue", "learning_rate=8.66065e-06,n_epochs=16"])
    ((params, cfg, spec),) = reference_trials(
        scripts, args, resolve_bounds(scripts, args), {"n_steps": "1024"})
    assert cfg == {"learning_rate": 8.66065e-06, "n_epochs": 16,
                   "lr_final": 8.66065e-06}
    assert spec == "learning_rate=8.66065e-06,n_epochs=16"


def test_references_are_the_first_trials_without_the_warm_start(domain, tmp_path) -> None:
    """A continuation's incumbent is not its script's L1, so --no-warm-start
    with --enqueue makes the first reference trial 0. --max-trials equal to
    the number enqueued must still run them all."""
    url = f"sqlite:///{tmp_path / 'studies.db'}"
    proc = _tune(domain, "--storage", url, "--study-name", "s", "--max-trials", "2",
                 "--total-timesteps", "10", "--eval-seeds", "1", "--no-warm-start",
                 "--train-arg", "n_steps=1024", "--range", "learning_rate=1e-6,3e-4",
                 "--derive", "lr_final=1",
                 "--enqueue", "learning_rate=8.66065e-06,n_epochs=2",
                 "--enqueue", "learning_rate=3.46426e-05,n_epochs=4")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    study = optuna.load_study(study_name="s", storage=url)
    assert study.user_attrs[pool.RECORD_ATTR]["enqueue"] == [
        "learning_rate=8.66065e-06,n_epochs=2", "learning_rate=3.46426e-05,n_epochs=4"]
    got = []
    for t in study.trials:
        assert t.state == optuna.trial.TrialState.COMPLETE
        rec = json.loads((domain / "results" / "tuning" / "s"
                          / f"trial_{t.number:04d}" / "received.json").read_text())
        got.append((t.user_attrs["reference"].split(",")[0], rec["learning_rate"],
                    rec["lr_final"], rec["n_epochs"]))
    assert got == [("learning_rate=8.66065e-06", 8.66065e-06, 8.66065e-06, 2),
                   ("learning_rate=3.46426e-05", 3.46426e-05, 3.46426e-05, 4)]
