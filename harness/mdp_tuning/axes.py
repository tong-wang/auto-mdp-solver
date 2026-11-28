"""Study-declared search axes (upstream #109).

A study reaches a train-script argument in two ways besides this one: as a knob
of the family space, which it searches, or through ``--train-arg``, which holds
it at one value for every trial. A tier-3 argument (spec §8.2: named locally,
one problem's own) could therefore be fixed for a study and never searched by
it, and a campaign that had measured such a lever had to split it across one
study per value. Then each study's sampler is blind to the other's trials, the
budget split between the values is fixed in advance, and the joint surface
exists only as a hand-made join of two study records.

``--search-arg DEST=A,B,…`` is the searching twin of ``--train-arg``. It
declares, for one study, a categorical axis over a train-script dest. The axis
is drawn like a family categorical, and the drawn value goes on the trial's
command line the way a ``--train-arg`` value does, and to the eval script too
when it takes the same dest. The family space does not change: the axis is the
study's, recorded on the study with its other space overrides, and no knob is
added to the space for every domain. That keeps §8.2 tier 2's single source of
truth intact.

What the harness cannot know is which layer the argument moves (§8.6: read the
layer tags off the knobs that actually moved). That duty stays where it is for
a ``--train-arg`` lever, with the escalation entry, and every report says so.

Two stages, because only the second can see the script:

- :func:`parse_search_args` (at the command line): the syntax, and the
  refusals that need only the family space and the other flags.
- :func:`declared_axes` (once the domain is loaded): each value typed and
  checked by the dest's own parser, ``type`` and ``choices``, and a boolean
  flag checked for both values being reachable. :func:`canonical_search_args`
  then gives the one spelling a study records, so a joining worker that asks
  for the same axis in other words (``1e-3`` and ``0.001``, reordered values)
  is not refused for it.
"""

from __future__ import annotations

import argparse

import optuna

from mdp_tuning.driver import _BOOL_WORDS, DomainScripts, build_cmd
from mdp_tuning.spaces import Bounds, Space, describe_axis

# Train-script dests no study searches: those it sets itself, those that name
# a run rather than configure it, the structural one, and outputs that are not
# levers at all. Each refusal says why.
UNSEARCHABLE: dict[str, str] = {
    "scenario_name": "the study's scenario (-s); one study tunes one scenario",
    "total_timesteps": "the study's trial budget (--total-timesteps)",
    "outdir": "where a trial writes, which the study sets per trial",
    "seed": "the trial's training seed, which the study sets (trial n trains "
            "on base + n); seeds are replicates, not a lever",
    "tag": "a ledger address (§8.2), which names a run and configures nothing",
    "n_envs": "structural and never tuned (§8.2), and the space's rollout "
              "bounds are read from it",
    "gym_log": "a diagnostic output, not a lever",
    "checkpoint_every_frac": "a diagnostic output, not a lever",
}


def _split(pair: str) -> tuple[str, list[str]]:
    dest, sep, value = pair.partition("=")
    dest = dest.strip()
    values = [v.strip() for v in value.split(",")]
    if not sep or not dest or not all(values):
        raise ValueError(f"--search-arg expects DEST=A,B,..., got {pair!r}")
    return dest, values


def parse_search_args(pairs: list[str], space: Space, algo: str,
                      train_arg: list[str], fix: list[str]) -> list[str]:
    """The ``--search-arg`` flags, checked as far as the command line can
    check them: ``DEST=A,B,…`` with at least two distinct values, and a dest
    no other flag or the family space already owns. Raises ``ValueError``
    naming what is wrong. The parser-dependent checks come later
    (:func:`declared_axes`)."""
    pinned = {p.partition("=")[0].strip() for p in train_arg}
    seen: set[str] = set()
    out = []
    for pair in pairs:
        dest, values = _split(pair)
        where = f"--search-arg {dest}"
        if dest in seen:
            raise ValueError(f"{where} given twice")
        seen.add(dest)
        if dest in space.knobs:
            raise ValueError(
                f"{where}: {dest} is a knob of the {algo} space, so the study "
                f"already searches it at its tier. Move its axis with "
                f"--choices / --range, or open its tier with --knobs")
        if dest in space.derived:
            raise ValueError(
                f"{where}: {dest} is derived from {space.derived[dest][0]} and "
                f"never searched (§8.2), so a schedule cannot invert. Change "
                f"its ratio with --derive")
        if dest in space.params:
            raise ValueError(
                f"{where}: the {algo} sampler draws a parameter of its own "
                f"named {dest!r}, and one study holds one parameter per name")
        if dest in UNSEARCHABLE:
            raise ValueError(f"{where}: {dest} is {UNSEARCHABLE[dest]}")
        if dest in pinned:
            raise ValueError(
                f"{where}: --train-arg also names {dest}. A pin holds it at "
                f"one value for every trial, and an axis searches it; give "
                f"one of the two")
        if dest in fix:
            raise ValueError(f"{where}: --fix also names {dest}")
        if len(set(values)) != len(values):
            raise ValueError(f"{where}: a value is listed twice")
        if len(values) < 2:
            raise ValueError(
                f"{where}: one value is a pin, not a search "
                f"(--train-arg {dest}={values[0]})")
        out.append(f"{dest}={','.join(values)}")
    return out


def typed_value(dest: str, arg, text: str):
    """One axis value as the train script's parser reads it, or a
    ``ValueError``. A boolean flag takes the words ``--train-arg`` takes
    (true/false, on/off, 1/0). A value-taking dest is passed through its own
    ``type`` and checked against its ``choices``, which is what argparse does
    with the token on the command line."""
    text = text.strip()
    if not arg.takes_value:
        value = _BOOL_WORDS.get(text.lower())
        if value is None:
            raise ValueError(f"{dest} is a boolean flag ({arg.flag}): its "
                             f"values are true/false, got {text!r}")
        return value
    try:
        value = (arg.type or str)(text)
    except (TypeError, ValueError, argparse.ArgumentTypeError) as err:
        raise ValueError(f"{dest} ({arg.flag}) does not take {text!r}: "
                         f"{err}") from None
    if arg.choices is not None and value not in arg.choices:
        raise ValueError(f"{dest} ({arg.flag}) takes {list(arg.choices)}, "
                         f"got {text!r}")
    if isinstance(value, bool):
        raise ValueError(
            f"{dest} ({arg.flag}) is declared type=bool, which reads every "
            f"non-empty token as True; a boolean axis needs a flag "
            f"(argparse.BooleanOptionalAction)")
    if type(value) not in (str, int, float):
        # optuna holds str/int/float/bool, and a value the CLI would turn into
        # anything else has no spelling that both it and the record can keep
        raise ValueError(
            f"{dest} ({arg.flag}): its parser type gives "
            f"{type(value).__name__}, not a string or a number, so the "
            f"value has no form a study can hold")
    return value


def declared_axes(scripts: DomainScripts, specs: list[str]) -> dict[str, tuple]:
    """``--search-arg`` → ``{dest: values}``, each value typed by the train
    script's parser, sorted, so that the list is one study's whichever order
    its launches gave. Refuses with a ``FATAL`` what the parser refuses, a
    list-valued dest, values that only *look* distinct (``1e-3``,
    ``0.001``), and a boolean flag whose other value the script cannot
    receive."""
    out: dict[str, tuple] = {}
    name = scripts.train_script.name
    for spec in specs:
        dest, texts = _split(spec)
        arg = scripts.train_args.get(dest)
        if arg is None:
            raise SystemExit(
                f"FATAL: --search-arg {dest}: {name} has no dest {dest!r}, "
                f"and an axis is checked against the script's own parser; "
                f"available: {sorted(d for d in scripts.train_args if d != 'help')}")
        if arg.multi:
            raise SystemExit(
                f"FATAL: --search-arg {dest}: {arg.flag} takes a list, and an "
                f"axis value is one token (a list-valued axis is out of scope; "
                f"--train-arg pins one)")
        try:
            values = [typed_value(dest, arg, t) for t in texts]
        except ValueError as err:
            raise SystemExit(f"FATAL: --search-arg {spec}: {err}") from None
        if len(set(values)) != len(values):
            raise SystemExit(
                f"FATAL: --search-arg {spec}: two of the values are one value "
                f"once {name}'s parser reads them")
        if not arg.takes_value:
            for v in values:
                try:
                    build_cmd(scripts.train_script, {dest: arg}, {dest: v})
                except ValueError as err:
                    raise SystemExit(
                        f"FATAL: --search-arg {spec}: {err}") from None
        out[dest] = tuple(sorted(values))
    return out


def _spelled(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return repr(value) if isinstance(value, float) else str(value)


def canonical_search_args(axes: dict[str, tuple]) -> list[str]:
    """The axes as the strings a study records and compares, one per dest,
    sorted. ``repr`` for a float, because the record is parsed back into
    the axis a joining worker draws from."""
    return [f"{dest}={','.join(_spelled(v) for v in values)}"
            for dest, values in sorted(axes.items())]


def centre(scripts: DomainScripts, dest: str):
    """The axis's value in the derivation (trial 0): the script's
    ``_L1_DERIVED`` where it lists the dest, the parser default otherwise. A
    string default is read through the dest's ``type``, as argparse reads
    it."""
    arg = scripts.train_args[dest]
    value = scripts.l1_derived.get(dest, arg.default)
    if arg.takes_value and isinstance(value, str):
        try:
            return typed_value(dest, arg, value)
        except ValueError:
            return value
    return value


def centre_problems(scripts: DomainScripts, args: argparse.Namespace,
                    bounds: Bounds | None) -> list[str]:
    """Declared axes that do not contain the derivation while the study's
    trial 0 is the derivation. The warm start would have to round it, and a
    one-token value has no nearest neighbour. With ``--no-warm-start`` trial 0
    is a reference or a draw, so the axis need not contain the derivation."""
    if bounds is None or not getattr(args, "warm_start", True):
        return []
    out = []
    for dest, values in sorted(bounds.declared.items()):
        value = centre(scripts, dest)
        if value not in values:
            source = ("_L1_DERIVED" if dest in scripts.l1_derived
                      else "the parser default")
            out.append(
                f"--search-arg {dest}: trial 0 is the derivation, and its "
                f"{dest}={_spelled(value) if value is not None else 'None'} "
                f"({source}) is not on the axis "
                f"{describe_axis(bounds, dest)}. Add it to the list, or pass "
                f"--no-warm-start for a study whose trial 0 is not the "
                f"derivation")
    return out


def centre_point(scripts: DomainScripts, bounds: Bounds | None) -> dict:
    """The warm start's value on each declared axis that contains the
    derivation."""
    if bounds is None:
        return {}
    out = {}
    for dest, values in bounds.declared.items():
        value = centre(scripts, dest)
        if value in values:
            out[dest] = value
    return out


def draw(trial: optuna.Trial, bounds: Bounds | None) -> dict:
    """One trial's values on the declared axes. They are drawn after the
    family space, in dest order, so the family's draws come first in every
    trial and a study that declares no axis is sampled as before."""
    if bounds is None:
        return {}
    return {dest: trial.suggest_categorical(dest, list(values))
            for dest, values in sorted(bounds.declared.items())}


def typers(scripts: DomainScripts, bounds: Bounds | None) -> dict:
    """``{dest: text -> value}`` for each declared axis, which is how an
    ``--enqueue`` value on an axis is read."""
    if bounds is None:
        return {}
    return {dest: (lambda text, d=dest: typed_value(d, scripts.train_args[d], text))
            for dest in bounds.declared}
