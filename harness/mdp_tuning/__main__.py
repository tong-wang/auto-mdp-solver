"""CLI for the domain-generic tuning harness.

    python -m mdp_tuning <domain_dir> [-s SCENARIO] [--metric NAME] \
        [--n-trials N | --max-trials N] [--total-timesteps N] [--eval-seeds N] \
        [--train-arg KEY=VALUE ...] [--eval-arg KEY=VALUE ...]

Examples:
    python -m mdp_tuning plugin/skills/mdp-solver/examples/inv_single -s simple \
        --metric cost_total_mean --n-trials 25
    python -m mdp_tuning plugin/skills/mdp-solver/examples/inv_single --show-space  # what would be tuned
    python -m mdp_tuning plugin/skills/mdp-solver/examples/inv_single -s simple --summary-only
    # one study of 36 trials, first come first served (pool.py): run on every worker
    python -m mdp_tuning <domain> -s <scenario> --study-name s --max-trials 36 \
        --seed $((41 + w)) --constant-liar

Optuna TPE proposes each trial from the algorithm-level space (spaces.py)
restricted to the knobs the domain's train script exposes. Each trial shells
out to the domain's own train + eval scripts; the study is stored in sqlite
under {domain}/results/tuning/, so interrupted sweeps resume with
the accumulated history intact.
"""

from __future__ import annotations

import argparse
import contextlib
import warnings
from dataclasses import replace
from pathlib import Path

import optuna

from mdp_tuning import axes, pool
from mdp_tuning.driver import (
    DomainScripts, EVAL_SEEDS_DESTS, build_cmd, load_domain, parse_overrides,
    resolve_metric, resolve_model, run_logged, tsv_column_means,
)
from mdp_tuning.spaces import (
    OPTIONAL_KNOBS, SPACES, TARGET_KL_OFF, Bounds, canonical_overrides,
    describe_axis, describe_change,
)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m mdp_tuning",
        description="Domain-generic hyperparameter tuning for spec-conformant "
                    "MDP domains (Optuna TPE over an algorithm-level space).",
    )
    p.add_argument("domain", type=str,
                   help="domain directory (path, or name relative to the repo root)")
    p.add_argument("-s", "--scenario_name", default=None, type=str,
                   help="scenario to tune on (default: the train script's own default)")
    p.add_argument("--algo", default="ppo", type=str, choices=sorted(SPACES))
    p.add_argument("--knobs", default=None, type=str,
                   choices=("core", "breadth", "all"),
                   help="knob tier to tune (SOLVE_LEVELS_PLAN §3.5): 'core' = "
                        "the high-impact knobs (default; right for ~25 trials); "
                        "'breadth' adds the second tier (use with ≥40 trials); "
                        "'all' also opens the frozen tier (clip, max_grad_norm, "
                        "gamma)")
    p.add_argument("--strict-knobs", action="store_true",
                   help="fail at launch when an in-tier knob has no matching "
                        "train-script dest (spec §8.2 tier 2). Implied whenever "
                        "--knobs is passed explicitly: asking for a tier and "
                        "silently getting a subset of it is the failure this "
                        "guards, and it is invisible in the result")
    p.add_argument("--fix", action="append", default=[], metavar="KNOB",
                   help="hold a knob at its L1-derived value instead of "
                        "tuning it (repeatable, spec §8.6) — the forced-move "
                        "lock; use --train-arg KEY=VALUE to pin at some other "
                        "value")
    p.add_argument("--range", action="append", default=[],
                   metavar="KNOB=LO,HI",
                   help="replace a numeric knob's range for this study "
                        "(repeatable): learning_rate, ent_coef, vf_coef, "
                        "gae_lambda, n_steps, batch_size, net_arch (its width; "
                        "powers of two for the last four). Set when the study "
                        "is created and recorded on it; the defaults are "
                        "recommendations, not constraints (upstream #108)")
    p.add_argument("--choices", action="append", default=[],
                   metavar="KNOB=A,B,...",
                   help="replace a categorical knob's list for this study "
                        "(repeatable): n_epochs, clip_init, max_grad_norm, "
                        "target_kl ('off' = a stop that never trips), kl_stop, "
                        "embed_dim, features_dim. Fixed when the study first "
                        "draws it — optuna refuses a categorical whose list "
                        "changes")
    p.add_argument("--derive", action="append", default=[],
                   metavar="DEST=FACTOR",
                   help="change a schedule ratio for this study (repeatable): "
                        "lr_final, clip_final = the tuned init x FACTOR, "
                        "0 < FACTOR <= 1; 1 holds the schedule flat, and a "
                        "factor above 1 is refused since it inverts it")
    p.add_argument("--search-arg", action="append", default=[],
                   metavar="DEST=A,B,...",
                   help="search a train-script argument that is no knob of "
                        "the space (repeatable; upstream #109): a categorical "
                        "axis over DEST, for this study only, the searching "
                        "twin of --train-arg. Checked against the script's "
                        "parser at launch (the dest, its type and choices; "
                        "trial 0's value must be listed unless "
                        "--no-warm-start), recorded on the study, and drawn "
                        "onto every trial's command line. A boolean flag "
                        "takes true,false. The harness cannot tell which "
                        "layer the argument moves, so the escalation entry "
                        "tags it")
    p.add_argument("--enqueue", action="append", default=[],
                   metavar="KNOB=V,KNOB=V,...",
                   help="a reference trial enqueued when the study is created "
                        "and scored like any other (repeatable, in order, "
                        "after the L1 warm start; with --no-warm-start the "
                        "first one is trial 0). It names every knob the study "
                        "searches and must sit exactly on the study's space — "
                        "a rounded reference is refused, not moved. List "
                        "values (net_arch) are comma-separated too: "
                        "net_arch=256,256,n_epochs=2")
    p.add_argument("--beta", default=1.0, type=float,
                   help="problem discount factor (objective.discount_factor): "
                        "gamma is searched in (beta-0.05, beta], beta reachable; "
                        "gamma > beta is never sampled")
    p.add_argument("--episode-len", default=None, type=int,
                   help="mean episode length T̄; with --min-rollout-episodes it "
                        "raises the n_steps lower bound so every rollout spans "
                        "the episode floor")
    p.add_argument("--min-rollout-episodes", default=10, type=int,
                   help="episodes each rollout buffer must span when "
                        "--episode-len is given (rollout = n_steps × n_envs)")
    p.add_argument("--no-warm-start", action="store_false", dest="warm_start",
                   default=True,
                   help="do not enqueue trial 0 = the L1-derived centre "
                        "(the script's _L1_DERIVED, its defaults where it "
                        "declares none)")
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--n-trials", default=25, type=int,
                        help="trials THIS worker runs (optuna's own count): W "
                             "workers x --n-trials k pre-assign k trials to "
                             "each, so a slow worker still owes its k after "
                             "the rest have exited")
    budget.add_argument("--max-trials", default=None, type=int, metavar="N",
                        help="study-wide budget shared by every worker: each "
                             "takes the next trial whenever it is free, until "
                             "the study holds N trials that did not FAIL. The "
                             "creating launch records the study's settings and "
                             "its seed base on the study (trial n trains on "
                             "base + n); later workers read them from there")
    p.add_argument("--max-fails", default=5, type=int, metavar="F",
                   help="with --max-trials: the study takes no new trial once "
                        "it holds F FAILED (unscored) trials. FAIL does not "
                        "count toward N, so without a cap a script that "
                        "crashes every trial is redrawn forever")
    p.add_argument("--max-consecutive-crashes", default=3, type=int,
                   metavar="K",
                   help="with --max-trials: this worker stops after K crashed "
                        "trials in a row (FAILED or PRUNED). First come, "
                        "first served hands the most trials to the fastest "
                        "worker, and a worker on a broken device is fast")
    p.add_argument("--create-only", action="store_true",
                   help="with --max-trials: create and record the study, "
                        "enqueue its warm start, and exit — so the workers "
                        "of a pool can all be launched with one command line")
    p.add_argument("--total-timesteps", default=200_000, type=int,
                   help="training budget per trial")
    p.add_argument("--eval-seeds", default=500, type=int,
                   help="eval episodes used to score each trial")
    p.add_argument("--seed", default=42, type=int,
                   help="TPE sampler seed, and the training seed of every "
                        "trial this worker runs; under --max-trials the "
                        "training seed is the study's recorded base + the "
                        "trial number instead, and the creating launch's "
                        "--seed is that base. A pool worker seeds each "
                        "study's sampler from --seed and the study name")
    p.add_argument("--constant-liar", dest="constant_liar", action="store_true",
                   help="for PARALLEL workers on one study: a RUNNING trial "
                        "counts as an observation at the worst value seen "
                        "until its score lands, so each worker's draw is "
                        "repelled from the ones already in flight. Off, every "
                        "worker that draws against the same completed table "
                        "proposes its mode. Off by default so a study's draws "
                        "stay reproducible; pass it on every worker of a "
                        "parallel launch")
    p.add_argument("--score-checkpoint", default="canonical", type=str,
                   choices=("canonical", "final"),
                   help="which artifact each trial is scored on: 'canonical' = "
                        "the run dir's own saved model (spec §8.4), so a "
                        "periodic checkpoint can never outrank it; 'final' = "
                        "the newest *.zip under the trial dir")
    p.add_argument("--metric", default="auto", type=str,
                   help="objective column in the eval TSV (default: the first "
                        "*_mean column in header order — the domain's primary "
                        "objective per spec §9.3)")
    p.add_argument("--minimize", action="store_true",
                   help="minimize the metric instead of maximizing")
    p.add_argument("--train-arg", action="append", default=[], metavar="KEY=VALUE",
                   help="fixed override forwarded to the train script (repeatable); "
                        "comma-separate list values, e.g. net_arch=64,64")
    p.add_argument("--eval-arg", action="append", default=[], metavar="KEY=VALUE",
                   help="fixed override forwarded to the eval script (repeatable)")
    p.add_argument("--study-name", action="append", default=None, type=str,
                   help="the study to run (default: {prefix}_{scenario}_{algo}). "
                        "Repeat it to make this worker serve a POOL of "
                        "--max-trials studies in one storage: when free it "
                        "takes the next trial of whichever joined study has "
                        "the largest share of its budget left")
    p.add_argument("--storage", default=None, type=str,
                   help="optuna storage URL (default: sqlite under "
                        "{domain}/results/tuning/)")
    p.add_argument("--timeout", default=None, type=float,
                   help="wall-clock budget PER WORKER, in seconds: no new "
                        "trial starts after this long from this worker's own "
                        "launch (a running trial finishes)")
    p.add_argument("--show-space", action="store_true",
                   help="print which knobs would be tuned for this domain and exit")
    p.add_argument("--summary-only", action="store_true",
                   help="print the best trials of an existing study and exit")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    # the three space overrides, validated and put in the one spelling a study
    # records — a joining worker compares its flags against the record, and
    # "5e2" must not contradict "512"
    space = SPACES[args.algo]
    if args.range or args.choices or args.derive:
        if space.parse_overrides is None:
            parser.error(f"the {args.algo} space takes no --range/--choices/"
                         f"--derive overrides")
        try:
            parsed = space.parse_overrides(args.range, args.choices, args.derive)
        except ValueError as err:
            parser.error(str(err))
        canon = canonical_overrides(parsed)
        args.range, args.choices, args.derive = (
            canon["range"], canon["choices"], canon["derive"])
    # a declared axis, as far as the command line can check it: the parser
    # it is typed by is the domain's, and main() reads it once it is loaded
    if args.search_arg:
        if space.bounds is None:
            parser.error(f"the {args.algo} space takes no --search-arg")
        try:
            args.search_arg = axes.parse_search_args(
                args.search_arg, space, args.algo, args.train_arg, args.fix)
        except ValueError as err:
            parser.error(str(err))
    # "core" is the default tier, but a *request* for a tier is a different
    # thing from falling into one, and only the request can be betrayed by a
    # missing dest — so the sentinel is resolved here rather than by argparse.
    args.knobs_explicit = args.knobs is not None
    if args.knobs is None:
        args.knobs = "core"
    # which dests the command line actually set: a worker joining a recorded
    # study takes the record's settings, and only a value it was *given* can
    # contradict the record — a default it fell into says nothing
    quiet = _build_arg_parser()
    for action in quiet._actions:
        action.default = argparse.SUPPRESS
    args.explicit = set(vars(quiet.parse_args(argv)))
    return args


def _resolve_domain_dir(name: str) -> Path:
    cand = Path(name)
    if cand.is_dir():
        return cand
    repo_root = Path(__file__).resolve().parent.parent
    cand = repo_root / name
    if cand.is_dir():
        return cand
    raise FileNotFoundError(f"domain directory not found: {name}")


def l1_defaults(scripts: DomainScripts, tunable: set[str]) -> dict[str, object]:
    """The L1-**derived** value of each tunable knob — the centre trial 0 claims.

    Read from the script's ``_L1_DERIVED`` (spec §8.4) where it declares one,
    and from the parser default otherwise. The two differ only after a
    promotion: §8.6 says the script's defaults *are* the L1 centre, which stops
    being true the moment a campaign adopts a discovered value as a default —
    and a warm start reading defaults would then enqueue the promoted value
    while calling it L1, so every Δ(L2−L1) the study reports would be measured
    from the wrong place. A script with no ``_L1_DERIVED`` is pre-convention,
    and for it the two are the same thing by §8.6's own statement.

    A ``None`` value is **kept**, not dropped. It means the script derives that
    knob at runtime (mab's ``norm_obs`` reads the observation mode inside
    ``parse_args``), so there is no single centre for the warm start to enqueue
    — and dropping it made that indistinguishable from a knob the space encoded
    successfully: trial 0 silently sampled it. Passing it on lets ``encode``
    refuse it, which is what the launch banner reports.
    """
    out: dict[str, object] = {}
    for k in tunable:
        if k in scripts.l1_derived:
            out[k] = scripts.l1_derived[k]
            continue
        v = scripts.train_args[k].default
        out[k] = tuple(v) if isinstance(v, list) else v
    return out


def derived_assignment(scripts: DomainScripts) -> dict[str, object]:
    """The derivation as train-script assignments — what every trial carries
    before the study's own deltas go on top.

    A trial's command sets the knobs the study *searches*, and every other dest
    falls to the parser default. That was harmless while §8.6's identity held —
    the defaults *were* the L1 centre — and stopped being harmless when §8.4
    separated the two: a promoted default, or one a script deliberately leaves
    null so L0 can exist at all, then rides on every trial in a knob nobody
    asked the study to move. Seeding from ``_L1_DERIVED`` makes a trial *be*
    the derivation plus the delta that was searched, which is the property
    Δ(L2−L1) is read off.

    Two omissions. A dest the train script does not expose is skipped —
    conformance's ``scripts.l1_derived`` check is what reports that. And a
    ``None`` derived value is skipped because there is nothing to put on a
    command line: it means the script computes that knob at runtime (§8.4's
    mab carve-out), so leaving the flag off *is* how the derivation is applied.

    One ``None`` is a value instead: §8.6 derives the KL stop off as
    ``target_kl=None``. Where the parser default is ``None`` too, leaving the
    flag off applies it; where the script keeps a numeric default, the trial
    carries the space's spelling of "off" (a target that never trips), or
    every trial would run with the stop on.
    """
    spelled = SPACES[scripts.algo].none_spelling if scripts.algo in SPACES else {}
    out: dict[str, object] = {}
    for k, v in scripts.l1_derived.items():
        if k not in scripts.train_args:
            continue
        if v is not None:
            out[k] = v
        elif k in spelled and scripts.train_args[k].default is not None:
            out[k] = spelled[k]
    return out


def promoted_knobs(scripts: DomainScripts) -> dict[str, tuple]:
    """Knobs whose parser default has moved off the derived value — ``(derived,
    default)`` each.

    That is a *promotion*: a campaign adopting a discovered value, which §8.4
    makes safe for run names (they diff the derivation, so the tag survives).
    Every trial carries the derivation explicitly (``derived_assignment``), in
    the tier and out of it, so what this reports is provenance rather than a
    defect: on these knobs the study's trials and a hand-run of the train
    script are different configurations, and the difference appears in no trial
    run name for exactly the reason §8.4 gives. It scans every derived knob
    rather than only the searched ones; the caller marks which is which.

    A ``None`` default **counts**. It is what a script writes when the derived
    value cannot be its default — adi_flex keeps ``target_kl`` and
    ``clip_final`` null so L0 can have no KL valve and a constant schedule —
    which is the strongest form of the divergence, not an absent one. Skipping
    it is what let 583 trials run at ``target_kl=None`` against a derived 0.02
    with no banner anywhere (upstream #64).
    """
    out: dict[str, tuple] = {}
    for k, derived in sorted(scripts.l1_derived.items()):
        spec = scripts.train_args.get(k)
        if spec is None:
            continue                      # conformance reports this one
        default = tuple(spec.default) if isinstance(spec.default, list) else spec.default
        if default != derived:
            out[k] = (derived, default)
    return out


def unmatched_knobs(scripts: DomainScripts, algo: str, tier: str) -> list[str]:
    """In-tier knobs the train script exposes no matching dest for (§8.2 tier 2).

    ``OPTIONAL_KNOBS`` are the extractor-shaped ones only some architectures
    have; their absence is a fact about the domain, not a broken contract.
    """
    space = SPACES[algo]
    tier_knobs = space.tiers.get(tier, space.knobs)
    return [k for k in tier_knobs
            if k not in scripts.train_args and k not in OPTIONAL_KNOBS]


def show_space(scripts: DomainScripts, algo: str, tier: str = "all",
               pinned: set[str] = frozenset(),
               locked: set[str] = frozenset(),
               args: argparse.Namespace | None = None,
               bounds: Bounds | None = None,
               fixed_train: dict | None = None) -> None:
    space = SPACES[algo]
    tier_knobs = space.tiers.get(tier, space.knobs)
    tunable = [k for k in tier_knobs
               if k in scripts.train_args and k not in pinned and k not in locked]
    outside = [k for k in space.knobs if k not in tier_knobs]
    skipped = [k for k in tier_knobs if k not in scripts.train_args]
    pinned_shown = [k for k in space.knobs if k in pinned]
    locked_shown = [k for k in tier_knobs if k in locked]
    print(f"domain   : {scripts.prefix}  ({scripts.directory})")
    print(f"algo     : {algo}  (tier: {tier})")
    print(f"train    : {scripts.train_script.name}")
    print(f"eval     : {scripts.eval_script.name}")
    seeds_dest = next((d for d in EVAL_SEEDS_DESTS if d in scripts.eval_args), None)
    print(f"eval episodes flag : {scripts.eval_args[seeds_dest].flag if seeds_dest else 'NOT FOUND'}")
    declared = sorted(bounds.declared) if bounds is not None else []
    searched = tunable + [f"{k} [study-declared]" for k in declared]
    print(f"tunable  ({len(searched)}): {', '.join(searched)}")
    if pinned_shown:
        print(f"pinned   ({len(pinned_shown)}): {', '.join(pinned_shown)} "
              "(fixed via --train-arg)")
    if locked_shown:
        print(f"locked   ({len(locked_shown)}): {', '.join(locked_shown)} "
              "(held at the derived value via --fix)")
    if outside:
        opens = "all" if tier == "breadth" else "breadth|all"
        print(f"out-of-tier ({len(outside)}): {', '.join(outside)} "
              f"(open with --knobs {opens})")
    if skipped:
        print(f"skipped  ({len(skipped)}): {', '.join(skipped)} "
              "(not exposed by the train script)")
    if args is not None and bounds is not None:
        print_space(scripts, args, bounds, set(tunable), fixed_train or {})
    rot = unmatched_knobs(scripts, algo, tier)
    if rot:
        print(f"WARNING: in-tier knob(s) with no matching train-script flag: "
              f"{', '.join(rot)} — the script predates the spec's required "
              f"dests, or a dest was renamed (unmatched-knob lint)")


def report_readiness(scripts: DomainScripts, args: argparse.Namespace) -> None:
    """What a study would find wrong, answered without launching one.

    Both facts below are otherwise discoverable only at launch — one as a fatal,
    one as a banner warning — and both are properties of the *script*, so a
    maintainer should be able to ask them of a domain directly.
    """
    space = SPACES[args.algo]
    reach = []
    for tier in ("core", "breadth", "all"):
        rot = [k for k in unmatched_knobs(scripts, args.algo, tier)
               if k not in set(args.fix)]
        reach.append(f"{tier} " + ("ok" if not rot else f"BLOCKED({', '.join(rot)})"))
    print(f"tier reach : {'  |  '.join(reach)}")

    if space.encode is None:
        return
    fixed_train = _pins(scripts, args)
    tunable = resolve_tunable(scripts, args, fixed_train)
    bounds = resolve_bounds(scripts, args)
    promoted = promoted_knobs(scripts)
    searched = tunable | set(bounds.declared if bounds is not None else ())
    if promoted:
        detail = "; ".join(
            f"{k}: derived {d!r}, default {f!r}"
            + ("" if k in searched else " (outside this tier — held at the "
                                        "derivation in every trial)")
            for k, (d, f) in promoted.items())
        print(f"promoted   : {len(promoted)} knob(s) whose default has moved "
              f"off the derivation — {detail}")
        print(f"             every trial command carries the derived value, so "
              f"a hand-run of {scripts.train_script.name} without those flags "
              f"is a different configuration (§8.4)")
    enq, skipped, snapped = space.encode(l1_defaults(scripts, tunable),
                                         **sample_kwargs_for(scripts, args),
                                         bounds=bounds)
    enq.update(axes.centre_point(scripts, bounds))
    trial0 = trial0_config(scripts, args, bounds, enq, tunable, skipped,
                           fixed_train)
    if trial0:
        print(f"trial 0    : {_cfg_line(trial0)}")
    if not skipped and not snapped:
        print(f"warm start : trial 0 = the L1 centre ({len(enq)} knobs encoded)")
        return
    # spec §8.6: trial 0 carries the study's whole claim to measuring Δ(L2−L1),
    # so both ways it can fall short of L1 are answerable before launch
    if snapped:
        moved = "; ".join(f"{k} {a!r}->{u!r}" for k, (a, u) in sorted(snapped.items()))
        print(f"warm start : trial 0 = L1 ROUNDED to the grid — {moved}")
    if skipped:
        detail = ", ".join(f"{k}={scripts.train_args[k].default!r}"
                           for k in sorted(skipped))
        print(f"warm start : trial 0 is NOT the L1 centre — the space refuses "
              f"{detail} outright, so it is sampled instead")


def _cfg_line(cfg: dict) -> str:
    """A trial configuration on one line, the KL stop's "off" spelled out."""
    def show(k, v):
        if k == "target_kl" and isinstance(v, (int, float)) and v >= TARGET_KL_OFF:
            return f"off({v:g})"
        return f"{v:g}" if isinstance(v, float) else str(v)
    return ", ".join(f"{k}={show(k, v)}" for k, v in sorted(cfg.items()))


def step_budget(assign: dict) -> float | None:
    """learning_rate × n_epochs of one trial's assignment — the part of how
    far a rollout can move the policy (§8.6, the displacement per rollout)
    that two knobs share, so a study that searches both can confound them.
    ``None`` when the script does not take both."""
    try:
        return float(assign["learning_rate"]) * float(assign["n_epochs"])
    except (KeyError, TypeError, ValueError):
        return None


def print_summary(study: optuna.Study, top: int = 5,
                  eval_seeds: int | None = None) -> None:
    # a COMPLETE row with "failed" set is a crash an earlier rule scored: it
    # has a value and no model, so it is no candidate for the top
    done = [t for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE
            and "failed" not in t.user_attrs]
    if not done:
        print("no completed trials yet.")
        return
    reverse = study.direction == optuna.study.StudyDirection.MAXIMIZE
    done.sort(key=lambda t: t.value, reverse=reverse)
    print(f"\n=== {study.study_name}: {len(done)} completed trials; top {top} ===")
    for t in done[:top]:
        lr_ep = t.user_attrs.get("lr_x_n_epochs")
        print(f"  trial {t.number:3d}  value={t.value:.4f}  "
              + (f"lr*n_epochs={lr_ep:.3g}  " if isinstance(lr_ep, (int, float))
                 else "")
              + f"cfg={t.user_attrs.get('cfg', '?')}")
    best = done[0]
    # the winner's full recorded eval row, name-blind: the study's objective
    # is one column of it, and a block-portable column (a regret, a ratio)
    # beside the raw one is what makes the number readable across studies
    means = {k: v for k, v in best.user_attrs.items()
             if k.endswith("_mean") and isinstance(v, (int, float))}
    if means:
        row = "  ".join(f"{k}={v:.4f}" for k, v in means.items())
        print(f"  -> winner's eval row: {row}")
    print(f"  -> best model: {best.user_attrs.get('model_path', '?')}"
          + (f"  (scored on {best.user_attrs['score_checkpoint']} checkpoint)"
             if "score_checkpoint" in best.user_attrs else ""))
    # spec §9.7: the trial layer is a different instrument from the protocol
    # layer, and this is the number a human reads — so the warning belongs at
    # the moment it is read, not only in the spec. A campaign that compared
    # these two layers directly closed a tuning round as a null result on an
    # inverted reading (upstream #25).
    block = f", {eval_seeds} seeds" if eval_seeds else ""
    print(f"  -> best trial value {best.value:.4f} is a TRIAL-LAYER score"
          f"{block} — not comparable to a protocol number (§9.7). Re-score the "
          f"winner with {{domain}}_ppo_eval.py before quoting it anywhere; it "
          f"is also a maximum over {len(done)} trials, so it flatters the "
          f"procedure even when it is honest about the artifact.")


def resolve_tunable(scripts: DomainScripts, args: argparse.Namespace,
                    fixed_train: dict) -> set[str]:
    """Tier knobs ∩ exposed dests, minus --train-arg pins and --fix locks."""
    space = SPACES[args.algo]
    tier_knobs = space.tiers.get(args.knobs, space.knobs)
    bad = [k for k in args.fix if k not in space.knobs]
    if bad:
        raise ValueError(f"--fix knob(s) not in the {args.algo} space: {bad}; "
                         f"known: {sorted(space.knobs)}")
    return {k for k in tier_knobs
            if k in scripts.train_args
            and k not in fixed_train and k not in set(args.fix)}


def sample_kwargs_for(scripts: DomainScripts,
                      args: argparse.Namespace) -> dict[str, object]:
    """Domain-context kwargs for the sampler (SOLVE_LEVELS_PLAN §3.4):
    structural n_envs from the script default, the rollout-episode floor
    translated into a per-env n_steps lower bound, and — where n_steps is not
    searched — the n_steps every trial runs, since the rollout it makes is
    what caps a minibatch and sets batch_size's default top (rollout/8)."""
    n_envs_spec = scripts.train_args.get("n_envs")
    n_envs = int(n_envs_spec.default) if n_envs_spec and n_envs_spec.default else 1
    min_n_steps = None
    if args.episode_len:
        min_n_steps = -(-args.min_rollout_episodes * args.episode_len // n_envs)
    # the derivation's own depth: core searches net_arch's width and holds the
    # layer count the train script derived (spaces.NET_DEPTH_RANGE)
    arch = scripts.train_args.get("net_arch")
    default_arch = arch.default if arch else None
    net_depth_default = (len(default_arch)
                         if isinstance(default_arch, (list, tuple)) and default_arch
                         else 2)
    return {"n_envs": n_envs, "min_n_steps": min_n_steps, "beta": args.beta,
            "tier": args.knobs, "net_depth_default": net_depth_default,
            "n_steps_fixed": _fixed_n_steps(scripts, args)}


def _pins(scripts: DomainScripts, args: argparse.Namespace) -> dict:
    return parse_overrides(getattr(args, "train_arg", []) or [],
                           scripts.train_args, "train")


def _fixed_n_steps(scripts: DomainScripts, args: argparse.Namespace) -> int | None:
    """The n_steps every trial runs when the study does not search it — the
    ``--train-arg`` pin, else the derivation, else the parser default — or
    ``None`` when it is searched (or unknowable)."""
    if "n_steps" not in scripts.train_args:
        return None
    pins = _pins(scripts, args)
    if "n_steps" in resolve_tunable(scripts, args, pins):
        return None
    value = pins.get("n_steps", scripts.l1_derived.get(
        "n_steps", scripts.train_args["n_steps"].default))
    try:
        return int(float(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


# the flags that set a study's space, as recorded on it and on every trial
# (``space_overrides``): the #108 overrides and the #109 declared axes
SPACE_FLAGS = ("range", "choices", "derive", "search_arg")


def overrides_of(args: argparse.Namespace) -> dict:
    """The study's space overrides, parsed from their recorded spelling."""
    space = SPACES[args.algo]
    flags = [getattr(args, f, []) or [] for f in ("range", "choices", "derive")]
    if not any(flags) or space.parse_overrides is None:
        return {}
    return space.parse_overrides(*flags)


def stored_choices(study: optuna.Study | None) -> dict[str, tuple]:
    """Each categorical list the study's own trials were drawn on.

    optuna keys a categorical by its ordered choices and refuses a different
    list for the same name anywhere in a study ("CategoricalDistribution does
    not support dynamic value space"), so these — not today's defaults — are
    the lists a study that already holds trials can still draw from."""
    out: dict[str, tuple] = {}
    if study is None:
        return out
    for t in study.get_trials(deepcopy=False):
        for name, dist in t.distributions.items():
            if (name not in out and isinstance(
                    dist, optuna.distributions.CategoricalDistribution)):
                out[name] = tuple(dist.choices)
    return out


def resolve_bounds(scripts: DomainScripts, args: argparse.Namespace,
                   study: optuna.Study | None = None) -> Bounds | None:
    """The study's resolved space: defaults, its overrides, and — for a study
    that already holds trials — the categorical lists it was drawn on.

    A list the study holds that differs from today's *default* is kept: the
    study resumes on it, and every report names it. One that differs from an
    *override* is refused here, before a trial is spent finding out — the
    first suggest would otherwise fail every trial with optuna's error."""
    space = SPACES[args.algo]
    if space.bounds is None:
        return None
    bounds = space.bounds(**sample_kwargs_for(scripts, args),
                          overrides=overrides_of(args))
    declared = getattr(args, "search_arg", None) or []
    if declared:
        bounds = replace(bounds,
                         declared=axes.declared_axes(scripts, declared))
    stored = stored_choices(study)
    conflicts = bounds.stored_conflicts(stored)
    if conflicts:
        detail = "; ".join(describe_change(k, c) for k, c in sorted(conflicts.items()))
        raise SystemExit(
            f"FATAL: --choices / --search-arg asks for a list this study "
            f"cannot draw from — {detail} (the study's own list first). "
            f"optuna fixes a categorical's choices the first time a study "
            f"draws it: give the study's own list to resume it, or start a "
            f"new study")
    return bounds.with_stored(stored)


def inert_overrides(scripts: DomainScripts, args: argparse.Namespace,
                    fixed_train: dict, bounds: Bounds | None) -> list[str]:
    """Overrides that would change nothing this study does: a knob the study
    does not search (out of tier, pinned, --fix'd, or not exposed), or a
    schedule ratio whose init is not searched or whose final the script does
    not expose or the operator pinned."""
    if bounds is None or not bounds.overridden:
        return []
    tunable = resolve_tunable(scripts, args, fixed_train)
    out = []
    for knob in sorted(bounds.overridden):
        if knob in bounds.derived:
            src = bounds.derived[knob][0]
            if (src not in tunable or knob not in scripts.train_args
                    or knob in fixed_train):
                out.append(f"--derive {knob} ({src} is not searched, or "
                           f"{knob} is pinned or not exposed)")
        elif knob not in tunable:
            out.append(f"{knob} (not searched in this study)")
    return out


def check_overrides(scripts: DomainScripts, args: argparse.Namespace,
                    fixed_train: dict, bounds: Bounds | None) -> None:
    """An override the study cannot apply is refused at launch, for the reason
    a missing in-tier dest is: the record would say the space was moved, and
    nothing downstream could tell that it was not."""
    inert = inert_overrides(scripts, args, fixed_train, bounds)
    if inert:
        raise SystemExit(
            f"FATAL: space override(s) this study would not apply — "
            f"{'; '.join(inert)}. Open the knob's tier (--knobs), drop its "
            f"--fix / --train-arg pin, or drop the override. (--show-space "
            f"lists the resolved space without launching.)")
    # a declared axis without the derivation on it: trial 0 could not be the
    # L1 centre, and a one-token value has no neighbour to round to
    off = axes.centre_problems(scripts, args, bounds)
    if off:
        raise SystemExit(f"FATAL: {'; '.join(off)}")


def derive_finals(cfg: dict, bounds: Bounds | None, scripts: DomainScripts,
                  fixed_train: dict, space) -> dict:
    """One-DOF schedule pairs: each exposed, unpinned final derived from its
    sampled init, so a schedule can never invert (factor <= 1)."""
    derived = bounds.derived if bounds is not None else space.derived
    for dest, (src, factor) in derived.items():
        if src in cfg and dest in scripts.train_args and dest not in fixed_train:
            # twelve significant figures, not ten decimal places: a learning
            # rate near 1e-5 kept five digits that way, and a flat schedule
            # (factor 1) came out a hair below its own init
            cfg[dest] = float(f"{cfg[src] * factor:.12g}")
    return cfg


def print_space(scripts: DomainScripts, args: argparse.Namespace,
                bounds: Bounds | None, tunable: set[str],
                fixed_train: dict) -> None:
    """The resolved axes of every searched knob and derived final, with each
    override and each kept list named — the space a trial is drawn from, which
    a knob list alone does not say once a study can move it."""
    if bounds is None:
        return
    space = SPACES[args.algo]
    rows = [k for k in space.knobs if k in tunable and describe_axis(bounds, k)]
    rows += [d for d, (src, _) in bounds.derived.items()
             if src in tunable and d in scripts.train_args and d not in fixed_train]
    rows += sorted(bounds.declared)
    for i, k in enumerate(rows):
        lead = "space    :" if i == 0 else "          "
        mark = "  OVERRIDDEN" if k in bounds.overridden else (
            "  KEPT" if k in bounds.kept else (
                "  STUDY-DECLARED" if k in bounds.declared else ""))
        print(f"{lead} {k} {describe_axis(bounds, k)}{mark}")
    for k, change in sorted(bounds.overridden.items()):
        print(f"OVERRIDDEN {describe_change(k, change)}")
    for k, change in sorted(bounds.kept.items()):
        print(f"KEPT       {describe_change(k, change)} — the study was drawn on "
              f"this list, and optuna fixes a categorical's choices within a "
              f"study")
    for k in sorted(bounds.declared):
        print(f"DECLARED   {k} {describe_axis(bounds, k)} — study-declared "
              f"(tier 3: the escalation entry tags its layer). No knob of the "
              f"{args.algo} space; this study searches it (--search-arg)")
    for line in inert_overrides(scripts, args, fixed_train, bounds):
        print(f"WARNING: override not applied: {line}")
    for line in axes.centre_problems(scripts, args, bounds):
        print(f"WARNING: the launch refuses this — {line}")


def trial0_config(scripts: DomainScripts, args: argparse.Namespace,
                  bounds: Bounds | None, enq: dict, tunable: set[str],
                  skipped: list[str], fixed_train: dict) -> dict:
    """Trial 0 as the train script will receive it: the enqueued params
    decoded through the study's own space, schedule finals derived."""
    space = SPACES[args.algo]
    kw = sample_kwargs_for(scripts, args)
    try:
        fixed = optuna.trial.FixedTrial(enq)
        cfg = space.sample(fixed, tunable - set(skipped), **kw, bounds=bounds)
        cfg.update(axes.draw(fixed, bounds))
    except (TypeError, ValueError):
        return {}
    return derive_finals(cfg, bounds, scripts, fixed_train, space)


_LIST_KNOBS = ("net_arch", "channels")


def _point_value(knob: str, text: str):
    """One ``--enqueue`` value, typed the way the sampler would produce it."""
    from mdp_tuning.driver import _BOOL_WORDS
    from mdp_tuning.spaces import BOOL_KNOBS
    text = text.strip()
    if knob in _LIST_KNOBS:
        return tuple(int(float(v)) for v in text.split(","))
    if knob in BOOL_KNOBS:
        if text.lower() not in _BOOL_WORDS:
            raise ValueError(f"{knob} is a boolean, got {text!r}")
        return _BOOL_WORDS[text.lower()]
    if knob == "kl_stop":
        return text
    if knob == "target_kl" and text.lower() == "off":
        return TARGET_KL_OFF
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{knob}={text!r} is not a number") from None


def parse_point(spec: str, knobs: tuple[str, ...],
                typers: dict | None = None) -> dict:
    """``learning_rate=3e-5,batch_size=2048,net_arch=256,256`` → a config.

    Pairs split at a comma that starts a new ``KNOB=``, so a list value keeps
    its own commas. ``typers`` reads the value on each study-declared axis,
    through the train script's own parser."""
    import re
    typers = typers or {}
    out: dict[str, object] = {}
    for pair in re.split(r",(?=\s*[A-Za-z_][A-Za-z0-9_]*\s*=)", spec):
        key, sep, value = pair.partition("=")
        key = key.strip()
        if not sep or not value.strip():
            raise ValueError(f"--enqueue expects KNOB=VALUE pairs, got {pair!r}")
        if key not in knobs and key not in typers:
            raise ValueError(f"--enqueue {key}: not a knob of this space or an "
                             f"axis the study declares; known: "
                             f"{sorted(set(knobs) | set(typers))}")
        if key in out:
            raise ValueError(f"--enqueue {key} given twice")
        out[key] = (typers[key](value) if key in typers
                    else _point_value(key, value))
    return out


def reference_trials(scripts: DomainScripts, args: argparse.Namespace,
                     bounds: Bounds | None, fixed_train: dict
                     ) -> list[tuple[dict, dict, str]]:
    """The study's ``--enqueue`` trials as ``(params, config, spec)``, or a
    refusal naming what is wrong — checked before the study exists.

    A reference trial is an anchor on the study's own scale (a campaign's old
    recipe, its current leader), so it is held to a stricter rule than the
    warm start: it names **every** knob the study searches (an unnamed one
    would be sampled, and the anchor would move), it names only knobs the
    study searches (a pinned one is set by its pin, not by the trial), and it
    must sit **exactly** on the study's space. Rounding is right for the L1
    centre, where the derivation is a prior; a reference is a measured
    configuration, and a rounded one is a different recipe."""
    specs = list(getattr(args, "enqueue", []) or [])
    space = SPACES[args.algo]
    if not specs:
        return []
    if space.encode is None:
        raise SystemExit(f"FATAL: the {args.algo} space cannot encode a "
                         f"reference trial (--enqueue)")
    tunable = resolve_tunable(scripts, args, fixed_train)
    kw = sample_kwargs_for(scripts, args)
    declared = bounds.declared if bounds is not None else {}
    searched = tunable | set(declared)
    out = []
    for i, spec in enumerate(specs, 1):
        where = f"--enqueue #{i} ({spec})"
        try:
            cfg = parse_point(spec, space.knobs, axes.typers(scripts, bounds))
        except ValueError as err:
            raise SystemExit(f"FATAL: {where}: {err}")
        extra = sorted(set(cfg) - searched)
        missing = sorted(searched - set(cfg))
        if extra:
            raise SystemExit(
                f"FATAL: {where} names {', '.join(extra)}, which this study does "
                f"not search — a pinned or out-of-tier knob is set by the "
                f"study, not by its trials (--train-arg pins it for every "
                f"trial)")
        if missing:
            raise SystemExit(
                f"FATAL: {where} does not name {', '.join(missing)}, which this "
                f"study searches — an unnamed knob would be sampled and the "
                f"reference would not be the configuration it names")
        params, skipped, snapped = space.encode(
            {k: v for k, v in cfg.items() if k not in declared}, **kw,
            bounds=bounds)
        # a declared axis has no grid to round to: the value is on it or not
        off_axis = sorted(k for k in declared if cfg[k] not in declared[k])
        params.update({k: cfg[k] for k in declared})
        if skipped or snapped or off_axis:
            off = [f"{k} {a!r}->{u!r}" for k, (a, u) in sorted(snapped.items())]
            off += [f"{k}={cfg[k]!r} refused" for k in sorted(skipped)]
            off += [f"{k}={cfg[k]!r} is not on the declared axis "
                    f"{describe_axis(bounds, k)}" for k in off_axis]
            raise SystemExit(
                f"FATAL: {where} is not on this study's space — "
                f"{'; '.join(off)}. Widen the space (--range / --choices / "
                f"--search-arg) so it contains the reference, or name the "
                f"value it has")
        decoded = trial0_config(scripts, args, bounds, params, tunable, [],
                                fixed_train)
        out.append((params, decoded, spec))
    return out


def enqueue_references(study: optuna.Study, refs: list[tuple[dict, dict, str]]
                       ) -> None:
    """Enqueue the reference trials on a study being created, each marked
    with the spec it came from so its row is findable in the table."""
    for i, (params, cfg, spec) in enumerate(refs, 1):
        study.enqueue_trial(params, user_attrs={"reference": spec})
        print(f"reference: enqueued #{i} — {_cfg_line(cfg)}")


def train_assignment(scripts: DomainScripts, args: argparse.Namespace,
                     scenario: str, trial_dir: Path,
                     fixed_train: dict, cfg: dict,
                     seed: int | None = None) -> dict[str, object]:
    """One trial's train-script assignment, in precedence order.

    *derivation → study-level → ``--train-arg`` → sampled.* The study level
    wins over the derivation because its three dests are the study's to set —
    a trial runs a trial budget, not the derived one — the operator wins over
    both, and the sampler wins last, since leaving the centre is what a
    searched knob is for. Trial 0 still sits *at* the centre: the warm start
    puts the derived values into ``cfg`` itself.

    ``seed`` is the trial's training seed when the study derives one (base +
    trial number under ``--max-trials``); otherwise every trial trains on the
    worker's ``--seed``.
    """
    assign: dict[str, object] = dict(derived_assignment(scripts))
    assign.update({
        "scenario_name": scenario,
        "total_timesteps": args.total_timesteps,
        "outdir": str(trial_dir),
    })
    if "seed" in scripts.train_args:
        assign["seed"] = args.seed if seed is None else seed
    assign.update(fixed_train)
    assign.update(cfg)
    return assign


def crash_state(trial: optuna.Trial, err: Exception) -> optuna.trial.TrialState:
    """How a trial whose training crashed (e.g. NaN divergence) ends: PRUNED,
    or FAIL while no trial has completed. Either way it carries no value, and
    its ``user_attrs["failed"]`` says why.

    PRUNED is what teaches TPE to avoid divergent regions instead of
    resampling them: TPE ranks a pruned trial with no intermediate value below
    every completed one, so it lands in the "bad" split, and it counts toward
    the random start like any other row. A FAIL row carries no signal at all.
    Nothing ranks it by value either: ``best_trial``, a summary table or a
    top-k funnel read COMPLETE rows, and a crash has no model to hand them.

    The rule it replaces scored the crash at the worst completed value, and
    with one completed trial that value *is* the best one. The stand-in tied
    the study's best, sat in TPE's good split once the random start ended and
    pulled draws toward a configuration that never trained, and a top-k
    consumer took a row with no model (upstream #103). Studies written before
    it may still hold such rows — COMPLETE, with ``failed`` set — and a
    consumer ranking COMPLETE rows skips them.

    FAIL is kept for a crash before any completion (upstream #76): then a broken
    script is likelier than a bad configuration, and FAIL is redrawn and capped
    (``--max-fails``) rather than spent from the budget.
    """
    trial.set_user_attr("failed", f"{err.__class__.__name__}: {err}"[:500])
    if any(t.state == optuna.trial.TrialState.COMPLETE
           and "failed" not in t.user_attrs for t in trial.study.trials):
        return optuna.trial.TrialState.PRUNED
    return optuna.trial.TrialState.FAIL


def make_objective(scripts: DomainScripts, args: argparse.Namespace,
                   scenario: str, study_dir: Path,
                   fixed_train: dict, fixed_eval: dict,
                   bounds: Bounds | None = None):
    draw, run = make_trial(scripts, args, scenario, study_dir,
                           fixed_train, fixed_eval, bounds=bounds)

    def objective(trial: optuna.Trial) -> float:
        return run(trial, draw(trial))

    return objective


def make_trial(scripts: DomainScripts, args: argparse.Namespace,
               scenario: str, study_dir: Path,
               fixed_train: dict, fixed_eval: dict,
               train_seed=None, bounds: Bounds | None = None):
    """One trial as two steps: ``draw(trial) -> cfg``, then ``run(trial, cfg)
    -> value``.

    They are split because a pool worker (pool.py) draws under the study's
    lock and trains outside it. TPE samples in ``trial.suggest_*``, not in
    ``study.ask()``, so a lock released after the ask would let the next
    worker draw against a RUNNING row with no parameters yet — and the
    constant liar would have nothing to repel it from. ``train_seed(trial)``
    gives the trial's training seed when the study derives one. ``bounds`` is
    the study's resolved space (:func:`resolve_bounds`), the defaults when
    omitted.
    """
    space = SPACES[args.algo]
    tunable = resolve_tunable(scripts, args, fixed_train)
    sample_kw = sample_kwargs_for(scripts, args)
    if bounds is None:
        bounds = resolve_bounds(scripts, args)
    overrides = {f: list(getattr(args, f, []) or [])
                 for f in SPACE_FLAGS if getattr(args, f, None)}
    declared = bounds.declared if bounds is not None else {}
    # a derivation the CLI cannot express fails identically on every trial, so
    # it fails here rather than spending the whole budget proving it
    try:
        build_cmd(scripts.train_script, scripts.train_args,
                  derived_assignment(scripts))
    except ValueError as err:
        raise SystemExit(
            f"FATAL: {scripts.train_script.name} derives a value its own CLI "
            f"cannot carry, so no trial can run the derivation — {err}")

    def draw(trial: optuna.Trial) -> dict:
        cfg = space.sample(trial, tunable, **sample_kw, bounds=bounds)
        # the study's declared axes, after the family's knobs (axes.draw)
        cfg.update(axes.draw(trial, bounds))
        # one-DOF schedule pairs: finals derived from the tuned init, so a
        # schedule can never invert (lr_final=lr/10, clip_final=clip_init/4,
        # or the study's own --derive factor, never above 1)
        derive_finals(cfg, bounds, scripts, fixed_train, space)
        trial.set_user_attr("cfg", str(cfg))
        # the space this row was drawn from, on the row itself: a trial read
        # out of the table on its own says which bounds it came from
        if overrides:
            trial.set_user_attr("space_overrides", overrides)
        return cfg

    def run(trial: optuna.Trial, cfg: dict) -> float:
        trial_dir = study_dir / f"trial_{trial.number:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        # where the trial ran: a pool's trials land on whichever worker was
        # free, so one study's rows can come from several devices
        trial.set_user_attr("worker", pool.worker_identity())

        seed = train_seed(trial) if train_seed else None
        train_assign = train_assignment(scripts, args, scenario, trial_dir,
                                        fixed_train, cfg, seed=seed)
        if "seed" in train_assign:
            trial.set_user_attr("train_seed", train_assign["seed"])
        budget = step_budget(train_assign)
        if budget is not None:
            trial.set_user_attr("lr_x_n_epochs", budget)
        try:
            run_logged(build_cmd(scripts.train_script, scripts.train_args, train_assign),
                       trial_dir / "train.log", scripts.directory)
            model = resolve_model(trial_dir, scenario=scenario, algo=args.algo,
                                  mode=args.score_checkpoint)
        except (RuntimeError, FileNotFoundError) as err:
            if crash_state(trial, err) == optuna.trial.TrialState.FAIL:
                print(f"[trial {trial.number}] training FAILED "
                      f"({err.__class__.__name__}) before any trial completed "
                      f"-> trial FAILED, redrawn; "
                      f"see {trial_dir / 'train.log'}", flush=True)
                raise
            print(f"[trial {trial.number}] training FAILED "
                  f"({err.__class__.__name__}) -> PRUNED, ranked below every "
                  f"completed trial; see {trial_dir / 'train.log'}", flush=True)
            raise optuna.TrialPruned(
                f"training crashed ({err.__class__.__name__})") from err

        eval_tsv = trial_dir / "eval.tsv"
        eval_assign: dict[str, object] = {
            "model_path": str(model),
            "outfile": str(eval_tsv),
        }
        if "scenario_name" in scripts.eval_args:
            eval_assign["scenario_name"] = scenario
        seeds_dest = next((d for d in EVAL_SEEDS_DESTS
                           if d in scripts.eval_args), None)
        if seeds_dest:
            eval_assign[seeds_dest] = args.eval_seeds
        # forward shared fixed settings the eval script also understands
        # (e.g. observation_mode must match training)
        for k, v in fixed_train.items():
            if k in scripts.eval_args and k not in eval_assign:
                eval_assign[k] = v
        # a declared axis is the searching twin of a --train-arg pin, and goes
        # to the eval script the same way: an observation mode the policy was
        # trained on is the one it is scored on
        for k in declared:
            if k in scripts.eval_args and k not in eval_assign and k in cfg:
                eval_assign[k] = cfg[k]
        eval_assign.update(fixed_eval)
        run_logged(build_cmd(scripts.eval_script, scripts.eval_args, eval_assign),
                   trial_dir / "eval.log", scripts.directory)

        cols, means = tsv_column_means(eval_tsv)
        metric = resolve_metric(args.metric, cols, means)
        for k, v in means.items():
            trial.set_user_attr(k, v)
        trial.set_user_attr("model_path", str(model))
        trial.set_user_attr("score_checkpoint", args.score_checkpoint)
        print(f"[trial {trial.number}] {metric}={means[metric]:.4f}  cfg={cfg}",
              flush=True)
        return means[metric]

    return draw, run


def make_sampler(seed: int, constant_liar: bool = False) -> optuna.samplers.TPESampler:
    """The study's sampler: TPE, with optuna's constant liar on request.

    Workers of one study run in parallel and share the storage, and a worker
    proposes its next trial from the rows it can see. Without the liar, TPE
    models COMPLETE rows only, so every worker that draws against the same
    completed table fits the same model and lands on its mode — the per-worker
    seed changes which candidates are scored, not where the mode is. A wave of
    12 workers then trains one configuration twelve times (observed: twelve
    draws inside lr 2.1-2.8e-4 / ent 2-3e-3 / one n_steps, the live draws
    reproduced to the digit by twelve fresh samplers on the frozen table).
    With the liar, a RUNNING trial enters the model at the worst value seen,
    so each draw repels the next: a worker that starts after another has
    drawn sees that point marked bad and proposes elsewhere.

    Off by default (`--constant-liar` turns it on): the sampler is not
    persisted in the storage, so the default decides whether a study's draws
    can be reproduced from its seed, and studies launched before the flag
    existed were drawn without it. One worker, or a study with no RUNNING
    rows, samples the same either way.
    """
    if not constant_liar:
        return optuna.samplers.TPESampler(seed=seed)
    # optuna 4.x marks the flag experimental and warns at construction; the
    # warning is the same on every launch and tells the operator nothing the
    # docstring above does not, so it stays out of the launch banner
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        return optuna.samplers.TPESampler(seed=seed, constant_liar=True)


def check_knob_reach(scripts: DomainScripts, args: argparse.Namespace) -> None:
    """spec §8.2 tier 2 — before the study directory exists, because a study
    that searches 7 knobs while its banner says 8 leaves no trace of the
    discrepancy in any artifact downstream of this launch.

    --fix is the operator saying "hold this at its derived value" — a knob
    deliberately outside the search, which is what a missing dest produces
    too, so it is asked-for rather than a silent shrink.
    """
    rot = [k for k in unmatched_knobs(scripts, args.algo, args.knobs)
           if k not in set(args.fix)]
    if rot and (args.knobs_explicit or args.strict_knobs):
        raise SystemExit(
            f"FATAL: --knobs {args.knobs} asks for {', '.join(rot)}, but "
            f"{scripts.train_script.name} exposes no matching dest — the study "
            f"would search a smaller space than it reports. Expose the flag(s), "
            f"or --fix {rot[0]} to lock it deliberately, or drop to a tier that "
            f"does not include them. (--show-space lists the resolved space "
            f"without launching.)")


def open_storage(spec: str):
    """The optuna storage behind a ``--storage`` URL, built once per launch so
    every study a pool worker joins shares it."""
    if spec.startswith("journal://"):
        # NFS-safe multi-node storage (cluster worker fleets): sqlite
        # corrupts under concurrent writers
        # on NFS; optuna's journal backend is append-only with advisory file
        # locks built for shared filesystems. URL form: journal:///abs/path.
        from optuna.storages import JournalStorage
        try:
            from optuna.storages.journal import (JournalFileBackend,
                                                 JournalFileOpenLock)
        except ImportError:  # optuna < 4 naming
            from optuna.storages import JournalFileOpenLock
            from optuna.storages import JournalFileStorage as JournalFileBackend
        jpath = spec[len("journal://"):]
        return JournalStorage(JournalFileBackend(
            jpath, lock_obj=JournalFileOpenLock(jpath)))
    return optuna.storages.get_storage(spec)


def warm_start(study: optuna.Study, scripts: DomainScripts,
               args: argparse.Namespace, fixed_train: dict,
               bounds: Bounds | None = None) -> None:
    """Enqueue trial 0 = the L1 centre on an empty study.

    SOLVE_LEVELS_PLAN §3.6: trial 0 = the derived value of every tunable knob
    (§8.4's _L1_DERIVED, the script's defaults where it declares none). The
    study then directly measures what tuning adds over L1. It is encoded
    against the study's own space, so a centre the study's overrides make
    representable is enqueued exactly.
    """
    space = SPACES[args.algo]
    if not (args.warm_start and space.encode is not None and not study.trials):
        return
    tunable = resolve_tunable(scripts, args, fixed_train)
    sample_kw = sample_kwargs_for(scripts, args)
    if bounds is None:
        bounds = resolve_bounds(scripts, args, study)
    # one reader for the centre, shared with --show-space: a readiness
    # report that answers a different question from the launch it predicts
    # is worse than no report
    defaults = l1_defaults(scripts, tunable)
    promoted = promoted_knobs(scripts)
    if promoted:
        print(f"warm start: {len(promoted)} knob(s) PROMOTED — the script "
              f"default has moved off the derived value (§8.4); every trial "
              f"command carries the derivation, not the default:")
        for dest, (derived, default) in promoted.items():
            mark = ("searched, and trial 0 sits at the derivation"
                    if dest in tunable
                    or (bounds is not None and dest in bounds.declared)
                    else "outside the searched tier, held at the derivation "
                         "in every trial")
            print(f"         {dest}: derived {derived!r}, "
                  f"default {default!r} — {mark}")
        study.set_user_attr("l1_promoted",
                            {k: [repr(d), repr(f)] for k, (d, f) in promoted.items()})
    enq, skipped, snapped = space.encode(defaults, **sample_kw, bounds=bounds)
    # each declared axis at the derivation; the launch has already refused an
    # axis that does not list it (check_overrides)
    enq.update(axes.centre_point(scripts, bounds))
    if enq:
        source = ("_L1_DERIVED" if scripts.l1_derived
                  else "train-script defaults")
        study.enqueue_trial(enq)
        print(f"warm start: enqueued trial 0 = the L1 centre from {source} "
              f"({', '.join(sorted(enq))})")
        trial0 = trial0_config(scripts, args, bounds, enq, tunable, skipped,
                               fixed_train)
        if trial0:
            print(f"           trial 0 trains on {_cfg_line(trial0)}")
    # trial 0 is supposed to BE the L1 centre, which is what makes Δ(L2−L1)
    # readable off the study — so any distance from it is stated, and
    # recorded on the study so the record outlives this console.
    if snapped:
        print(f"WARNING: warm start: {len(snapped)} L1 default(s) are not "
              f"exactly representable and were moved to the nearest value "
              f"the space has — trial 0 is L1 rounded to the grid, not L1:")
        for dest, (asked, used) in sorted(snapped.items()):
            print(f"         {dest}: {asked!r} -> {used!r}")
        study.set_user_attr("warm_start_snapped",
                            {k: [repr(a), repr(u)] for k, (a, u) in snapped.items()})
    if skipped:
        print(f"WARNING: warm start: the {args.algo} space refuses "
              f"{sorted(skipped)} outright, so trial 0 SAMPLES it — trial 0 "
              f"is then not the L1 centre and the study does not measure "
              f"what tuning adds over L1. A refusal is a signal, not a "
              f"rounding error (§8.6): γ > β, an n_steps under the rollout "
              f"floor, or a structure with no nearest neighbour.")
        for dest in sorted(skipped):
            print(f"         {dest}={defaults.get(dest)!r}")
        study.set_user_attr("warm_start_skipped", sorted(skipped))


def print_banner(study_name: str, storage_spec: str, scenario: str,
                 fixed_train: dict, fixed_eval: dict,
                 args: argparse.Namespace, budget: str, sampler: str) -> None:
    print(f"study    : {study_name}  ({storage_spec})")
    print(f"scenario : {scenario}")
    print(f"fixed    : train={fixed_train or '{}'}  eval={fixed_eval or '{}'}")
    print(f"budget   : {budget}")
    print(f"scored on: {args.score_checkpoint} checkpoint, metric={args.metric}")
    print(f"sampler  : {sampler}")


def report_study(study: optuna.Study, study_dir: Path, eval_seeds: int) -> None:
    State = optuna.trial.TrialState
    # three crash outcomes, not one: a PRUNED crash is in the TPE model below
    # every completion, a FAIL row is in nothing and is redrawn, and a COMPLETE
    # row with "failed" set is a stand-in an earlier rule scored (upstream #103)
    pruned = [t for t in study.trials
              if t.state == State.PRUNED and "failed" in t.user_attrs]
    unscored = [t for t in study.trials if t.state == State.FAIL]
    stand_ins = [t for t in study.trials
                 if t.state == State.COMPLETE and "failed" in t.user_attrs]
    if pruned:
        print(f"{len(pruned)} trial(s) crashed in training (typically NaN "
              f"divergence) and were PRUNED — see their train.log")
    if unscored:
        print(f"{len(unscored)} trial(s) FAILED and are unscored (a training "
              f"crash before any trial completed, or an eval/scoring crash) — "
              f"trials {', '.join(str(t.number) for t in unscored)}; "
              f"see their train.log / eval.log")
    if stand_ins:
        print(f"{len(stand_ins)} crashed trial(s) carry a penalty value an "
              f"earlier mdp_tuning scored and have no model — trials "
              f"{', '.join(str(t.number) for t in stand_ins)}; left out of "
              f"the summary below")
    print_summary(study, eval_seeds=eval_seeds)
    report_importances(study, study_dir)


def main() -> None:
    args = parse_args()

    domain_dir = _resolve_domain_dir(args.domain)
    scripts = load_domain(domain_dir, algo=args.algo)
    # the declared axes in the spelling a study records: typed by the train
    # script's parser, so a joining worker's flags compare with the record by
    # what they mean, not by how they were written
    if args.search_arg:
        args.search_arg = axes.canonical_search_args(
            axes.declared_axes(scripts, args.search_arg))

    if args.show_space:
        fixed_train = _pins(scripts, args)
        show_space(scripts, args.algo, tier=args.knobs,
                   pinned=set(fixed_train), locked=set(args.fix), args=args,
                   bounds=resolve_bounds(scripts, args),
                   fixed_train=fixed_train)
        report_readiness(scripts, args)
        for i, (_, cfg, _) in enumerate(reference_trials(
                scripts, args, resolve_bounds(scripts, args), fixed_train), 1):
            print(f"reference  : #{i} {_cfg_line(cfg)}")
        return

    scenario = args.scenario_name or str(scripts.train_args["scenario_name"].default)
    tuning_root = scripts.directory / "results" / "tuning"
    tuning_root.mkdir(parents=True, exist_ok=True)
    names = args.study_name or [f"{scripts.prefix}_{scenario}_{args.algo}"]
    storage_spec = args.storage or f"sqlite:///{tuning_root / 'optuna.db'}"
    # whichever process opens a fresh sqlite file first creates its schema,
    # and two that open it at once collide ("table alembic_version already
    # exists") — so the open goes under the pool lock wherever one exists,
    # which is what lets budgeted workers be launched together. Best effort
    # here: a filesystem that refuses the lock fails a budgeted launch where
    # it takes the lock for real, and leaves a --n-trials launch as it was
    try:
        with pool.lock_for(storage_spec) or contextlib.nullcontext():
            storage = open_storage(storage_spec)
    except pool.LockUnavailable:
        storage = open_storage(storage_spec)

    if args.summary_only:
        for name in names:
            study = optuna.create_study(
                study_name=name, storage=storage,
                direction="minimize" if args.minimize else "maximize",
                load_if_exists=True)
            print_summary(study, eval_seeds=args.eval_seeds)
        return

    # a study recorded with a study-wide budget is run under it whichever
    # flags this launch carries: the record, not the command line, says how
    # the study counts
    record = pool.read_record(storage, names[0])[0] if len(names) == 1 else None
    if (args.max_trials is not None or len(names) > 1 or args.create_only
            or record is not None):
        run_budgeted(args, scripts, storage, storage_spec, names, tuning_root)
        return
    worker_only = sorted({"max_fails", "max_consecutive_crashes"} & args.explicit)
    if worker_only:
        raise SystemExit(
            f"FATAL: --{worker_only[0].replace('_', '-')} applies only to a "
            f"study-wide budget (--max-trials); with --n-trials every worker "
            f"stops after its own count")
    run_per_worker(args, scripts, storage, storage_spec, names[0], scenario,
                   tuning_root)


def check_declared_on_resume(study: optuna.Study,
                             args: argparse.Namespace) -> None:
    """A ``--n-trials`` study resumed with other declared axes than it was
    created with is refused. A changed list would fail on optuna's first
    suggest anyway (:func:`resolve_bounds` catches that first). A dropped
    axis would not fail anywhere: the resumed trials would run at the
    derivation while the earlier ones searched it, and the table would mix
    two spaces with nothing in it to say so. An added axis is the same
    mistake the other way round. The axes are set when a study is created,
    and the study's ``space_overrides`` attribute says what they were."""
    held = (study.user_attrs.get("space_overrides") or {}).get("search_arg", [])
    given = list(getattr(args, "search_arg", []) or [])
    if held != given:
        raise SystemExit(
            f"FATAL: study {study.study_name!r} was created with declared "
            f"axes {held or 'none'}, and this launch gives {given or 'none'}. "
            f"A study's axes are set when it is created: give the study's own "
            f"--search-arg to resume it, or start a new study")


def run_per_worker(args: argparse.Namespace, scripts: DomainScripts,
                   storage, storage_spec: str, study_name: str, scenario: str,
                   tuning_root: Path) -> None:
    """``--n-trials``: this worker runs its own count, optuna's ``optimize``."""
    check_knob_reach(scripts, args)
    fixed_train = parse_overrides(args.train_arg, scripts.train_args, "train")
    fixed_eval = parse_overrides(args.eval_arg, scripts.eval_args, "eval")
    study_dir = tuning_root / study_name
    study_dir.mkdir(parents=True, exist_ok=True)

    check_overrides(scripts, args, fixed_train, resolve_bounds(scripts, args))
    refs = reference_trials(scripts, args, resolve_bounds(scripts, args),
                            fixed_train)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize" if args.minimize else "maximize",
        sampler=make_sampler(args.seed, args.constant_liar),
        load_if_exists=True,
    )
    bounds = resolve_bounds(scripts, args, study)
    if study.trials:
        check_declared_on_resume(study, args)
    elif bounds is not None and (bounds.overridden or bounds.declared):
        # a --n-trials study has no record; the overrides it was created with
        # still go on it (and on every trial), so the table says its space
        study.set_user_attr("space_overrides", {
            f: getattr(args, f) for f in SPACE_FLAGS if getattr(args, f)})
    print_banner(study_name, storage_spec, scenario, fixed_train, fixed_eval,
                 args,
                 budget=f"{args.n_trials} trials x {args.total_timesteps} "
                        f"steps, {args.eval_seeds} eval seeds"
                        + (f", timeout {args.timeout}s" if args.timeout else ""),
                 sampler=f"TPE seed {args.seed}, constant liar "
                         f"{'on' if args.constant_liar else 'off'}")
    show_space(scripts, args.algo, tier=args.knobs,
               pinned=set(fixed_train), locked=set(args.fix), args=args,
               bounds=bounds, fixed_train=fixed_train)
    fresh = not study.trials
    warm_start(study, scripts, args, fixed_train, bounds=bounds)
    if fresh:
        enqueue_references(study, refs)
    elif refs:
        print(f"reference: NOT enqueued — study {study_name!r} already holds "
              f"trials, and reference trials go on a study when it is created")

    study.optimize(
        make_objective(scripts, args, scenario, study_dir, fixed_train,
                       fixed_eval, bounds=bounds),
        n_trials=args.n_trials,
        timeout=args.timeout,
        # a diverging config (e.g. NaN policy at high lr) fails its own trial,
        # not the study
        catch=pool.CATCH,
    )
    report_study(study, study_dir, args.eval_seeds)


def run_budgeted(args: argparse.Namespace, scripts: DomainScripts,
                 storage, storage_spec: str, names: list[str],
                 tuning_root: Path) -> None:
    """``--max-trials`` / a pool: one budget per study, shared by every worker
    that joins it, drawn first come first served under one lock (pool.py)."""
    if "n_trials" in args.explicit:
        raise SystemExit(
            "FATAL: --n-trials counts the trials of ONE worker, and this launch "
            "runs a study-wide budget (--max-trials, a pool, or a study "
            "recorded with one) — drop --n-trials")
    if args.create_only and len(names) > 1:
        raise SystemExit(
            "FATAL: --create-only creates one study; give each pool study its "
            "own creating launch, then start the pool workers")
    lock = pool.storage_lock(storage_spec)
    pooled = len(names) > 1
    loaded = {args.algo: scripts}

    def scripts_for(algo: str) -> DomainScripts:
        if algo not in loaded:
            loaded[algo] = load_domain(scripts.directory, algo=algo)
        return loaded[algo]

    who = pool.worker_identity()
    print(f"worker   : {who['host']} pid {who['pid']}, CUDA_VISIBLE_DEVICES="
          f"{who['cuda_visible_devices']}; --seed {args.seed}"
          + (f"; timeout {args.timeout:g}s" if args.timeout else "")
          + f"; stops after {args.max_consecutive_crashes} crashed trials in "
            f"a row")
    members: list[tuple[pool.Member, Path, int]] = []
    # joining happens under the lock too, so two launches that both find a
    # study empty cannot both create it, record it, and enqueue its trial 0
    with lock:
        for name in names:
            members.append(join_study(args, scripts, scripts_for, storage,
                                      storage_spec, name, tuning_root, pooled))
    if args.create_only:
        print(f"created  : {names[0]} — start its workers with --study-name "
              f"{names[0]} and --storage {storage_spec}")
        return

    stop = pool.run_worker([m for m, _, _ in members], lock,
                           timeout=args.timeout,
                           max_consecutive_crashes=args.max_consecutive_crashes)
    print(f"\nworker stopped: {stop}")
    for member, study_dir, eval_seeds in members:
        report_study(member.study, study_dir, eval_seeds)


def join_study(args: argparse.Namespace, scripts: DomainScripts, scripts_for,
               storage, storage_spec: str, name: str, tuning_root: Path,
               pooled: bool) -> tuple[pool.Member, Path, int]:
    """Create a budgeted study from this launch's flags, or join one from its
    record. Called under the pool lock."""
    record, n_trials = pool.read_record(storage, name)
    creating = record is None
    if creating:
        if n_trials:
            raise SystemExit(
                f"FATAL: study {name!r} holds {n_trials} trial(s) and no "
                f"study-wide budget record: it was launched with --n-trials, "
                f"so its trials trained on per-worker seeds that base + n "
                f"cannot describe, and the settings this launch would record "
                f"are a guess at the ones it ran with. Finish it with "
                f"--n-trials, or start a new study")
        if pooled:
            raise SystemExit(
                f"FATAL: pool study {name!r} has no record — a pool worker "
                f"takes each study's settings from the study itself. Create "
                f"it first: one launch with --study-name {name} --max-trials N "
                f"and its own settings (--create-only to create it and exit)")
        if args.max_trials is None:
            raise SystemExit(
                f"FATAL: --create-only needs --max-trials: study {name!r} does "
                f"not exist yet and a budget is part of its record")
        if args.max_trials < 1 or args.max_fails < 1:
            raise SystemExit("FATAL: --max-trials and --max-fails must be >= 1")
        sargs = args
        sscripts = scripts
        scenario = args.scenario_name or str(
            scripts.train_args["scenario_name"].default)
        record = pool.make_record(args, scripts.prefix, scenario)
    else:
        if record.get("domain") != scripts.prefix:
            raise SystemExit(
                f"FATAL: study {name!r} was recorded for domain "
                f"{record.get('domain')!r}, and this worker runs "
                f"{scripts.prefix!r} — a pool spans one domain")
        too_new = pool.unreadable(record)
        if too_new:
            raise SystemExit(f"FATAL: study {name!r} cannot be served by this "
                             f"worker — {too_new}")
        diffs = pool.record_mismatches(args, record)
        if diffs:
            raise SystemExit(
                f"FATAL: study {name!r} was recorded with other settings than "
                f"this launch gives — {'; '.join(diffs)}. A study's settings "
                f"are fixed by its creating launch: drop the flag(s) to take "
                f"the record's, or start a new study")
        sargs = pool.apply_record(args, record)
        sscripts = scripts_for(sargs.algo)
        scenario = sargs.scenario_name

    check_knob_reach(sscripts, sargs)
    fixed_train = parse_overrides(sargs.train_arg, sscripts.train_args, "train")
    fixed_eval = parse_overrides(sargs.eval_arg, sscripts.eval_args, "eval")
    check_overrides(sscripts, sargs, fixed_train, resolve_bounds(sscripts, sargs))
    refs = reference_trials(sscripts, sargs, resolve_bounds(sscripts, sargs),
                            fixed_train) if creating else []
    study_dir = tuning_root / name
    study_dir.mkdir(parents=True, exist_ok=True)
    tpe_seed = pool.sampler_seed(args.seed, name) if pooled else args.seed
    study = optuna.create_study(
        study_name=name, storage=storage,
        direction="minimize" if sargs.minimize else "maximize",
        sampler=make_sampler(tpe_seed, sargs.constant_liar),
        load_if_exists=True)
    bounds = resolve_bounds(sscripts, sargs, study)
    if creating:
        study.set_user_attr(pool.RECORD_ATTR, record)

    base = record["seed_base"]
    counted, fails = pool.counts(study)
    print_banner(name, storage_spec, scenario, fixed_train, fixed_eval, sargs,
                 budget=f"study-wide {record['max_trials']} trials (holds "
                        f"{counted}; FAIL cap {record['max_fails']}, holds "
                        f"{fails}) x {sargs.total_timesteps} steps, "
                        f"{sargs.eval_seeds} eval seeds — "
                        + ("recorded by this launch" if creating
                           else "settings from the study's record"),
                 sampler=f"TPE seed {tpe_seed}"
                         + (f" (from --seed {args.seed} and the study name)"
                            if pooled else "")
                         + f", constant liar "
                           f"{'on' if sargs.constant_liar else 'off'}; trial n "
                           f"trains on seed {base} + n")
    show_space(sscripts, sargs.algo, tier=sargs.knobs,
               pinned=set(fixed_train), locked=set(sargs.fix), args=sargs,
               bounds=bounds, fixed_train=fixed_train)
    if creating:
        warm_start(study, sscripts, sargs, fixed_train, bounds=bounds)
        enqueue_references(study, refs)

    draw, run = make_trial(sscripts, sargs, scenario, study_dir, fixed_train,
                           fixed_eval, train_seed=lambda t: base + t.number,
                           bounds=bounds)
    member = pool.Member(name=name, study=study,
                         max_trials=record["max_trials"],
                         max_fails=record["max_fails"], draw=draw, run=run)
    return member, study_dir, sargs.eval_seeds


def report_importances(study: optuna.Study, study_dir: Path) -> None:
    """Per-study parameter importances (fANOVA) — the empirical feedback that
    turns the tier assignment from a literature prior into a measured one
    (SOLVE_LEVELS_PLAN §3.8). Accretes into the escalation playbook."""
    try:
        from optuna.importance import get_param_importances
        imp = get_param_importances(study)
    except Exception as err:  # <2 completed trials, missing sklearn, …
        print(f"(param importances unavailable: "
              f"{err.__class__.__name__}: {err})")
        return
    print("\nparam importances (fANOVA):")
    for k, v in imp.items():
        print(f"  {k:24s} {v:.4f}")
    out = study_dir / "param_importances.txt"
    out.write_text("".join(f"{k}\t{v:.6f}\n" for k, v in imp.items()))
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
