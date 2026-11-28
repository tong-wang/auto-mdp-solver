"""Algorithm-level Optuna search spaces.

Each space is defined once per algorithm — broad, RL-Baselines3-Zoo-style
ranges over that algorithm's knobs — and intersected at runtime with the
flags the domain's train script actually exposes. This moves the judgment
from "what matters for this problem" (per-domain, arbitrary) to "what are
the algorithm's knobs and their plausible ranges" (fixed once, reusable).

The space obeys the derivation↔tuning contract (SOLVE_LEVELS_PLAN §3,
"center and radius"): the L1-derived config is the center, the space is the
radius and must contain it —

- **containment**: γ's range includes β exactly (`gamma_at_beta`), so the
  derived γ=β is always expressible;
- **tiers**: priority is membership, not weights. `core` is always worth
  tuning; `breadth` needs a larger trial budget; `all` adds the knobs that
  are frozen at the derived value by default (clip, max_grad_norm, γ).
  Extractor knobs (embed_dim/features_dim/channels) sit in `core` because
  they are exposure-gated: only arch-capable train scripts expose them;
- **one-DOF schedules**: schedule pairs are derived, never tuned jointly —
  `lr_final = learning_rate/10`, `clip_final = clip_init/4` (`DERIVED`);
- **encode**: the inverse mapping (script-default cfg → trial params) that
  lets the driver enqueue the L1 config as the warm-start trial 0.

The ranges below are the space's **defaults**, not its constraints (upstream
#108). A study may move a bound (``--range``), replace a choice list
(``--choices``) or change a schedule ratio (``--derive``) when it is created;
:func:`ppo_bounds` resolves the defaults and those overrides into one
:class:`Bounds`, which the sampler, the encoder and every report read. The
radius has to be able to follow a campaign's evidence: §8.6 lets the *centre*
move with a measured result, and once it leaves a fixed radius the containment
this module promises is gone. What stays a refusal does not become an
override: γ > β, an ``n_steps`` under the rollout floor, a ``batch_size``
above the rollout, a schedule whose final exceeds its init.

A study may also search an argument the space has no knob for: a tier-3
train-script dest it declares as an axis of its own (``--search-arg``, upstream
#109). The axis rides on :class:`Bounds` (``declared``) so that every report
reads one resolved space, but it belongs to the script and not to the
algorithm, so it is typed, checked and drawn in :mod:`mdp_tuning.axes`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable

import optuna


# net_arch is drawn as two ORDERED axes rather than one categorical over named
# shapes. Three reasons, in order of force: (1) a categorical's choice tuple is
# part of its identity, so growing the old four-label list made every existing
# study unresumable ("CategoricalDistribution does not support dynamic value
# space") — retiring the categorical and introducing two new params does not,
# and an int range can be widened later without the same break; (2) ordered
# axes let TPE generalize "wider helped" instead of learning 12 unrelated
# labels, which is what makes a 12-shape grid searchable at core-tier budget;
# (3) width and depth have different standing in §8.6 — see NET_DEPTH_RANGE.
# The train-script dest stays `net_arch`, so --fix and --train-arg are unmoved.
# Dropped in the move: (400, 300), the one non-uniform shape (TD3/SAC heritage,
# no domain here defaults to it); --train-arg net_arch=400,300 still pins it.
NET_WIDTH_LOG2: tuple[int, int] = (5, 8)      # 32, 64, 128, 256
NET_DEPTH_RANGE: tuple[int, int] = (2, 4)

CHANNELS_CHOICES: dict[str, tuple[int, ...]] = {
    "small": (32, 64),
    "wide":  (64, 128),
    "deep":  (32, 64, 64),
}

# Dests drawn as a plain boolean categorical — no grid, so nothing to snap to:
# a value is either one of the two or it is not a value at all. Ordered,
# because the sampler draws them in this order.
BOOL_KNOBS: tuple[str, ...] = ("norm_obs", "norm_reward", "normalize_advantage")

CLIP_INIT_CHOICES = [0.1, 0.2, 0.3, 0.4]
# §8.6's brake rows (upstream #107): the passes per rollout are a derived value
# that is a real guess, so n_epochs is searched at core. The small counts are
# where a cheap simulator with a discrete policy wants it (a 2048 bracket read
# 2 > 1 > 3 > 4, each contrast 5/5 seeds), and 10 stays because it is the
# other branch of the same row — the PPO paper's MuJoCo value, still derived
# for expensive rollouts or a smooth continuous policy — and the space must
# contain the centre it is searched around.
N_EPOCHS_CHOICES = [1, 2, 3, 4, 10]
MAX_GRAD_NORM_CHOICES = [0.3, 0.5, 1.0, 5.0]
EMBED_DIM_CHOICES = [4, 8, 16, 32]
FEATURES_DIM_CHOICES = [64, 128, 256]
# The KL stop is sent as a number on every value, "off" included: the train
# scripts spell "no stop" four different ways (a negative value, a zero, a
# None default, no spelling at all), so the one portable form is a target the
# stop cannot reach. SB3 trips at 1.5 × target on one minibatch's approx_kl, so
# a target of 1000 nats never trips — and it is what downstream campaigns
# already pass by hand (`--target_kl 1000`).
TARGET_KL_OFF = 1000.0
TARGET_KL_CHOICES = [0.01, 0.02, 0.03, 0.05, TARGET_KL_OFF]
# The stop's granularity, exposure-gated: SB3's own test is per minibatch; a
# script that also implements a rollout-level test after each epoch exposes it
# as `--kl-stop {minibatch,epoch}` (dest `kl_stop`).
KL_STOP_CHOICES = ["minibatch", "epoch"]

# Every numeric range, in the units the train script takes — not the sampler's
# internal coordinates — because these are what `--range` overrides.
N_STEPS_LOG2: tuple[int, int] = (8, 12)       # 256 … 4096
BATCH_LOG2: tuple[int, int] = (5, 9)          # 32 … 512, raised to rollout/8
RANGES: dict[str, tuple[float, float]] = {
    "learning_rate": (1e-5, 3e-3),
    "ent_coef":      (1e-8, 0.1),
    "vf_coef":       (0.2, 1.0),
    "gae_lambda":    (0.8, 0.9995),
    "n_steps":       (2 ** N_STEPS_LOG2[0], 2 ** N_STEPS_LOG2[1]),
    "batch_size":    (2 ** BATCH_LOG2[0], 2 ** BATCH_LOG2[1]),
    "net_arch":      (2 ** NET_WIDTH_LOG2[0], 2 ** NET_WIDTH_LOG2[1]),  # width
}
# how each range is drawn: log-uniform, uniform, log-uniform on 1−λ (so the
# region near the ceiling resolves), or an integer power of two
RANGE_SCALE: dict[str, str] = {
    "learning_rate": "log", "ent_coef": "log", "vf_coef": "linear",
    "gae_lambda": "lambda", "n_steps": "pow2", "batch_size": "pow2",
    "net_arch": "pow2",
}

CHOICES: dict[str, list] = {
    "n_epochs": N_EPOCHS_CHOICES, "clip_init": CLIP_INIT_CHOICES,
    "max_grad_norm": MAX_GRAD_NORM_CHOICES, "target_kl": TARGET_KL_CHOICES,
    "kl_stop": KL_STOP_CHOICES, "embed_dim": EMBED_DIM_CHOICES,
    "features_dim": FEATURES_DIM_CHOICES,
}


def n_steps_log2_low(min_n_steps: int | None, lo: int = N_STEPS_LOG2[0],
                     hi: int = N_STEPS_LOG2[1]) -> int:
    """Lower log2 bound for n_steps, raised by the domain's rollout floor
    (≥ min_rollout_episodes·T̄/n_envs transitions per env), capped at the
    space's own upper bound."""
    if min_n_steps:
        lo = max(lo, math.ceil(math.log2(min_n_steps)))
    return min(lo, hi)


def _log2(value: float) -> int:
    return int(round(math.log2(value)))


@dataclass(frozen=True)
class Bounds:
    """One study's resolved space: the defaults with its overrides applied.

    ``overridden`` maps each knob or derived dest a study override moved to
    ``(default, used)`` — what every report names. ``kept`` maps a categorical
    whose list was taken from the study's own stored trials instead of the
    default to ``(default, kept)``: optuna fixes a categorical's choices the
    first time a study draws it, so a study resumed after the default list
    changed must keep drawing from the list it started with.

    ``declared`` maps each study-declared axis (``--search-arg``, upstream
    #109) to its values, typed by the train script's parser: a tier-3 argument
    this study searches that is no knob of the family space. The family's
    sampler never sees it; the driver draws it after the family's own knobs,
    so a study that declares none draws exactly what it drew before.
    """

    ranges: dict[str, tuple[float, float]]
    choices: dict[str, tuple]
    derived: dict[str, tuple[str, float]]
    overridden: dict[str, tuple] = field(default_factory=dict)
    kept: dict[str, tuple] = field(default_factory=dict)
    declared: dict[str, tuple] = field(default_factory=dict)

    def log2_range(self, knob: str) -> tuple[int, int]:
        lo, hi = self.ranges[knob]
        return _log2(lo), _log2(hi)

    def with_stored(self, stored: dict[str, tuple]) -> "Bounds":
        """These bounds with each categorical list the study already holds.

        A list the study holds that differs from the *default* is kept (and
        reported); one that differs from an *override* is the operator asking
        for a space this study cannot have, and is refused by the caller —
        see :func:`stored_conflicts`.
        """
        choices = dict(self.choices)
        kept = dict(self.kept)
        for knob, held in stored.items():
            if knob in choices and tuple(held) != tuple(choices[knob]) \
                    and knob not in self.overridden:
                kept[knob] = (tuple(choices[knob]), tuple(held))
                choices[knob] = tuple(held)
        return replace(self, choices=choices, kept=kept)

    def stored_conflicts(self, stored: dict[str, tuple]) -> dict[str, tuple]:
        """Overridden categoricals and declared axes whose list differs from
        the study's own."""
        out = {}
        for k, held in stored.items():
            if k in self.declared:
                asked = self.declared[k]
            elif k in self.overridden and k in self.choices:
                asked = self.choices[k]
            else:
                continue
            if tuple(held) != tuple(asked):
                out[k] = (tuple(held), tuple(asked))
        return out


def ppo_bounds(*, n_envs: int = 1, n_steps_fixed: int | None = None,
               overrides: dict | None = None, **_ignored) -> Bounds:
    """Resolve the PPO space: defaults, then a study's overrides.

    One default follows the domain instead of a literal: ``batch_size``'s upper
    bound is raised to **rollout/8**, the top of §8.6's own band, for the
    largest rollout a trial can have (the top of the ``n_steps`` range when
    ``n_steps`` is searched, the fixed value otherwise, times ``n_envs``). The
    old literal 2^9 sat at the band's *bottom* edge for a 16,384-row rollout
    and below it entirely past that. It is a widened int range, which a study
    created under the old bound resumes across. A ``--range batch_size``
    replaces the default whole; either way a trial's minibatch is still capped
    at that trial's rollout.
    """
    overrides = overrides or {}
    ranges = dict(RANGES)
    choices = {k: tuple(v) for k, v in CHOICES.items()}
    derived = dict(PPO_DERIVED)
    overridden: dict[str, tuple] = {}
    asked = dict(overrides.get("range", {}))
    batch = asked.pop("batch_size", None)
    for knob, (lo, hi) in asked.items():
        overridden[knob] = (ranges[knob], (lo, hi))
        ranges[knob] = (lo, hi)
    # the rollout-following default comes after any n_steps override (it reads
    # the n_steps top) and before a batch_size one (which it is the default of)
    steps = n_steps_fixed if n_steps_fixed else ranges["n_steps"][1]
    rollout = int(steps) * max(1, int(n_envs))
    top = max(BATCH_LOG2[1], int(math.floor(math.log2(max(rollout, 1) / 8))))
    ranges["batch_size"] = (ranges["batch_size"][0], 2 ** top)
    if batch is not None:
        overridden["batch_size"] = (ranges["batch_size"], tuple(batch))
        ranges["batch_size"] = tuple(batch)
    for knob, values in overrides.get("choices", {}).items():
        overridden[knob] = (choices[knob], tuple(values))
        choices[knob] = tuple(values)
    for dest, factor in overrides.get("derive", {}).items():
        src, default = derived[dest]
        overridden[dest] = (default, factor)
        derived[dest] = (src, factor)
    return Bounds(ranges=ranges, choices=choices, derived=derived,
                  overridden=overridden)


def sample_ppo(trial: optuna.Trial, tunable: set[str], *,
               n_envs: int = 1, min_n_steps: int | None = None,
               beta: float = 1.0, tier: str = "all",
               net_depth_default: int = 2,
               n_steps_fixed: int | None = None,
               bounds: Bounds | None = None) -> dict[str, object]:
    """Draw one PPO configuration; only dests present in *tunable* are set.

    ``beta`` is the problem's intrinsic discount factor
    (``objective.discount_factor``): γ is sampled in (β−0.05, β] with β
    itself reachable — γ > β is never sampled (strictly dominated: more
    bias against the objective *and* more variance). ``bounds`` is the study's
    resolved space (:func:`ppo_bounds`); omitted, the defaults.
    """
    b = bounds or ppo_bounds(n_envs=n_envs, n_steps_fixed=n_steps_fixed)
    cfg: dict[str, object] = {}

    def put(dest: str, draw: Callable[[], object]) -> None:
        if dest in tunable:
            cfg[dest] = draw()

    def _draw_gamma() -> float:
        if trial.suggest_categorical("gamma_at_beta", [True, False]):
            return round(beta, 6)
        return round(beta - trial.suggest_float(
            "beta_minus_gamma", 1e-4, 0.05, log=True), 6)

    def choice(dest: str):
        return trial.suggest_categorical(dest, list(b.choices[dest]))

    put("learning_rate", lambda: trial.suggest_float(
        "learning_rate", *b.ranges["learning_rate"], log=True))
    put("ent_coef",      lambda: trial.suggest_float(
        "ent_coef", *b.ranges["ent_coef"], log=True))
    # gamma / gae_lambda sampled as (β-x) / (1-x) so the log scale resolves
    # the interesting region near the ceiling
    put("gamma",         _draw_gamma)
    # Range is deliberately wide and ABSOLUTE — never coupled to T̄. Two
    # campaigns measured opposite optima (mab #E35: λ≈0.99+, long deferred
    # credit; game2048 #E34/#E38: λ≈0.90-0.95 won, dense reward + spawn
    # noise), so no episode-relative floor is imposed: λ's optimum tracks
    # where consequences realize and what the noise costs, and the tuner
    # searches the full range. Floor 5e-4 → λ ≤ 0.9995 (credit horizon up
    # to ~2000 steps), so long-horizon values are inside the space — the
    # old 0.01 floor capped the horizon at 100 steps and made mab's
    # hand-set λ=0.994 unreachable AND un-enqueueable as a warm start.
    lam_lo, lam_hi = b.ranges["gae_lambda"]
    put("gae_lambda",    lambda: round(1.0 - trial.suggest_float(
        "one_minus_gae_lambda", round(1.0 - lam_hi, 12), round(1.0 - lam_lo, 12),
        log=True), 6))
    put("clip_init",     lambda: choice("clip_init"))
    steps_lo, steps_hi = b.log2_range("n_steps")
    put("n_steps",       lambda: 2 ** trial.suggest_int(
        "log2_n_steps", n_steps_log2_low(min_n_steps, steps_lo, steps_hi),
        steps_hi))
    put("n_epochs",      lambda: choice("n_epochs"))
    put("target_kl",     lambda: choice("target_kl"))
    put("kl_stop",       lambda: choice("kl_stop"))
    put("vf_coef",       lambda: trial.suggest_float("vf_coef", *b.ranges["vf_coef"]))
    put("max_grad_norm", lambda: choice("max_grad_norm"))
    def _draw_net_arch() -> tuple[int, ...]:
        width = 2 ** trial.suggest_int("log2_net_width", *b.log2_range("net_arch"))
        # Depth is a breadth-tier axis. §8.6's L1 rule derives a *width* from
        # obs dim and says nothing about layer count, so at core the
        # derivation's own depth stands and the search corrects only the number
        # the derivation actually produced; opening depth as well would triple
        # core's arch cardinality, which a ~25-trial tier cannot pay for.
        depth = (net_depth_default if tier == "core"
                 else trial.suggest_int("net_depth", *NET_DEPTH_RANGE))
        return (width,) * depth

    put("net_arch",      _draw_net_arch)
    # equivariant-head extractor knob — only exposed by equi-capable train scripts
    put("embed_dim",     lambda: choice("embed_dim"))
    # CNN-extractor knobs (spec §8.5) — only exposed by CNN-capable train scripts
    put("features_dim",  lambda: choice("features_dim"))
    # NOTE: use the dict's INSERTION order (size-ordered literal), NOT sorted().
    # Optuna keys a categorical by its ordered choices tuple and refuses to
    # resume a study whose recorded order differs — the first suggest raises
    # "ValueError: CategoricalDistribution does not support dynamic value
    # space" (nothing is corrupted; the study resumes once the original order is
    # restored). sorted() once reordered net_arch's labels to alphabetical and
    # made every pre-existing study unresumable. Corollary: never reorder or
    # insert entries in this dict once studies exist — growing a categorical is
    # a breaking change, which is why net_arch became two int axes instead. The
    # enqueue_trial warm start uses external values and is order-independent.
    put("channels",      lambda: CHANNELS_CHOICES[
        trial.suggest_categorical("channels", list(CHANNELS_CHOICES))])
    # Boolean knobs. Each has exactly two values and both are reachable from
    # the CLI, so a tier's only decision is whether the L1 value is a *prior*
    # the study may check or a verdict it holds — see the tier comments below.
    # Choice order is [True, False] and must never be reordered (see NOTE).
    for dest in BOOL_KNOBS:
        put(dest, lambda d=dest: trial.suggest_categorical(d, [True, False]))

    # batch_size last so it can respect the sampled n_steps and the domain's
    # structural n_envs (rollout buffer = n_steps × n_envs)
    if "batch_size" in tunable:
        batch = 2 ** trial.suggest_int("log2_batch_size", *b.log2_range("batch_size"))
        steps = cfg.get("n_steps", n_steps_fixed)
        if steps:
            batch = min(batch, int(steps) * max(1, n_envs))
        cfg["batch_size"] = batch

    return cfg


def _nearest(value, choices):
    """The declared choice closest to `value`, or None if it is not a number."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return min(choices, key=lambda c: abs(float(c) - v))


def _nearest_log2(value, lo: int, hi: int) -> int | None:
    """Nearest exponent within [lo, hi] — the grid n_steps/batch_size/width sit on."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v <= 0:
        return None
    return max(lo, min(hi, round(math.log2(v))))


def _clamp(value, lo: float, hi: float) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return max(lo, min(hi, float(value)))


def _same(a, b) -> bool:
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return tuple(a) == tuple(b)
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    except (TypeError, ValueError):
        return a == b


def _nearest_kl(value, choices):
    """target_kl's encode: ``None`` (no stop) and any target at or above
    :data:`TARGET_KL_OFF` are "off"; a non-positive value is a script's own
    spelling of no stop, which differs between scripts, so it has no portable
    reading and is refused; anything else goes to the nearest finite choice on
    a log scale (0.035 sits between 0.03 and 0.05, not beside 1000)."""
    finite = [c for c in choices if c < TARGET_KL_OFF]
    if value is None or (isinstance(value, (int, float))
                         and not isinstance(value, bool)
                         and value >= TARGET_KL_OFF):
        return TARGET_KL_OFF if TARGET_KL_OFF in choices else None
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        return None
    if not finite:
        return None
    return min(finite, key=lambda c: abs(math.log(c) - math.log(value)))


def encode_ppo(cfg: dict[str, object], *, n_envs: int = 1,
               min_n_steps: int | None = None,
               beta: float = 1.0, tier: str = "all", net_depth_default: int = 2,
               n_steps_fixed: int | None = None, bounds: Bounds | None = None,
               ) -> tuple[dict[str, object], list[str], dict[str, tuple]]:
    """Inverse of :func:`sample_ppo`: map a concrete config (typically the
    train script's own defaults = the L1-derived center) to trial params for
    ``study.enqueue_trial``. Returns ``(params, skipped, snapped)``.

    A default the space cannot represent **exactly** is moved to its nearest
    representable neighbour and recorded in ``snapped`` as ``(asked, used)``.
    Dropping it instead would leave Optuna to *sample* that knob for trial 0,
    which puts trial 0 an unbounded distance from L1 — a 0.0 ``ent_coef``
    becomes any value across seven decades. Snapping bounds the distance by the
    grid spacing (at most one rounding step), so the warm start stays the L1
    centre to within the resolution the space has. The move is never silent:
    every caller reports ``snapped``, because "trial 0 = L1" is exactly the
    claim a study's Δ(L2−L1) rests on.

    ``skipped`` is kept for values the space refuses **on purpose** rather than
    for want of resolution — those are signals, not rounding errors, and
    snapping them would paper over the thing worth seeing:

    - ``gamma`` above β: §8.6 rules γ > β out entirely (more bias against the
      objective *and* more variance), so a script defaulting there is stating a
      spec violation, not a value to round.
    - ``n_steps`` under the domain's rollout floor: the floor says the default
      was derived under a different T̄, so the default is *stale*; rounding it
      up would hide a derivation that needs redoing.
    - ``channels``: a CNN channel stack is a structure, not a scalar on a grid,
      so there is no "nearest" to move to.
    - a **boolean** knob whose script default is not a ``bool`` — a script that
      derives ``norm_obs`` from the observation mode inside ``parse_args``
      (``default=None``) has no single L1 value for the warm start to pin, and
      saying so is the point: trial 0 then samples that knob, and the study's
      Δ(L2−L1) is not measured against L1 for it.
    - a ``target_kl`` of zero or below: scripts disagree on what it means
      (no stop in one, a stop on every minibatch in another).

    ``bounds`` is the study's resolved space, so an incumbent a study's
    overrides make representable is encoded exactly rather than rounded to
    the default grid's edge.
    """
    b = bounds or ppo_bounds(n_envs=n_envs, n_steps_fixed=n_steps_fixed)
    params: dict[str, object] = {}
    skipped: list[str] = []
    snapped: dict[str, tuple] = {}

    def note(dest: str, asked, used) -> None:
        if not _same(asked, used):
            snapped[dest] = (asked, used)

    def categorical(dest: str, value) -> None:
        v = _nearest(value, b.choices[dest])
        if v is None:
            skipped.append(dest)
        else:
            params[dest] = v
            note(dest, value, v)

    for dest, value in cfg.items():
        if dest in ("learning_rate", "ent_coef", "vf_coef"):
            v = _clamp(value, *b.ranges[dest])
            if v is None:
                skipped.append(dest)
            else:
                params[dest] = v
                note(dest, value, v)
        elif dest == "gamma":
            if not isinstance(value, (int, float)):
                skipped.append(dest)
            elif value - beta > 1e-9:
                skipped.append(dest)          # refused by rule, not resolution
            elif beta - value < 1e-4:
                params["gamma_at_beta"] = True
                note(dest, value, beta)
            else:
                off = min(beta - value, 0.05)
                params["gamma_at_beta"] = False
                params["beta_minus_gamma"] = round(off, 6)
                note(dest, value, round(beta - off, 6))
        elif dest == "gae_lambda":
            lam_lo, lam_hi = b.ranges["gae_lambda"]
            om = _clamp(1.0 - value, round(1.0 - lam_hi, 12),
                        round(1.0 - lam_lo, 12)) if isinstance(
                value, (int, float)) else None
            if om is None:
                skipped.append(dest)
            else:
                params["one_minus_gae_lambda"] = round(om, 6)
                note(dest, value, round(1.0 - om, 6))
        elif dest in ("clip_init", "n_epochs", "max_grad_norm",
                      "embed_dim", "features_dim"):
            categorical(dest, value)
        elif dest == "target_kl":
            v = _nearest_kl(value, b.choices["target_kl"])
            if v is None:
                skipped.append(dest)
            else:
                params["target_kl"] = v
                note(dest, value, v)
        elif dest == "kl_stop":
            if value in b.choices["kl_stop"]:
                params["kl_stop"] = value
            else:
                skipped.append(dest)          # a mode has no nearest neighbour
        elif dest == "n_steps":
            steps_lo, steps_hi = b.log2_range("n_steps")
            lo = n_steps_log2_low(min_n_steps, steps_lo, steps_hi)
            exp = _nearest_log2(value, steps_lo, steps_hi)
            if exp is None or exp < lo:
                skipped.append(dest)          # stale vs the rollout floor
            else:
                params["log2_n_steps"] = exp
                note(dest, value, 2 ** exp)
        elif dest == "net_arch":
            shape = tuple(value) if isinstance(value, (list, tuple)) else ()
            exp = _nearest_log2(shape[0], *b.log2_range("net_arch")) if shape else None
            if exp is None:
                skipped.append(dest)
            else:
                # at core the script's own depth stands whatever it is — the
                # axis is not searched there, so it is not rounded either
                depth = (len(shape) if tier == "core"
                         else max(NET_DEPTH_RANGE[0],
                                  min(NET_DEPTH_RANGE[1], len(shape))))
                params["log2_net_width"] = exp
                if tier != "core":
                    params["net_depth"] = depth
                note(dest, shape, (2 ** exp,) * depth)
        elif dest == "channels":
            label = next((k for k, v in CHANNELS_CHOICES.items()
                          if tuple(v) == tuple(value)), None) \
                if isinstance(value, (list, tuple)) else None
            if label:
                params["channels"] = label
            else:
                skipped.append(dest)          # a stack has no nearest neighbour
        elif dest in BOOL_KNOBS:
            if isinstance(value, bool):
                params[dest] = value
            else:
                skipped.append(dest)  # derived at runtime — no L1 value here
        elif dest == "batch_size":
            exp = _nearest_log2(value, *b.log2_range("batch_size"))
            if exp is None:
                skipped.append(dest)
            else:
                params["log2_batch_size"] = exp
                note(dest, value, 2 ** exp)
        else:
            skipped.append(dest)
    return params, skipped, snapped


# The tiers are budget scopes, and membership follows one question: how much
# does the L1 derivation already know? core corrects the knobs whose derived
# value is a real guess; breadth opens what the derivation does not produce at
# all; the frozen tier is what stays at its derived value unless asked for.
PPO_TIER_CORE: tuple[str, ...] = (
    # gae_lambda earns core on evidence, not symmetry: §8.6 gives it the longest
    # rule in the L1 table, two campaigns bracket its optimum an order of
    # magnitude apart (mab #E35, where short credit left 2 of 3 seeds unable to
    # learn at all; game2048 #E34/#E38), and the spec states outright that it is
    # per-instance and never a transferable constant.
    "learning_rate", "net_arch", "n_steps", "ent_coef", "gae_lambda",
    # n_epochs earns core the way gae_lambda did (upstream #107): §8.6 now
    # derives it from the rollout cost and the policy class rather than fixing
    # it, and the one measurement says the derivation's old 10 sat 20k (~12 %)
    # under a fixed 2 on a cheap simulator with a sharp discrete policy, 5/5
    # seeds — a derived value that is a real guess
    "n_epochs",
    # exposure-gated extractor knobs: only arch-capable scripts expose them,
    # and when they do, tuning them is the point
    "embed_dim", "features_dim", "channels",
)
PPO_TIER_BREADTH: tuple[str, ...] = PPO_TIER_CORE + (
    # + net_arch's DEPTH axis, which core holds at the script's own value
    "batch_size", "vf_coef",
    # target_kl is the brake on the passes, and it interacts with the learning
    # rate core is already searching. §8.6 derives it off at 2 passes and 0.02
    # at 10 (upstream #107); frozen, a study could cross neither way — the
    # configuration that won was unreachable from every 0.02-deriving domain
    "target_kl",
    # gamma is bounded by the problem: the sampler draws in (β-0.05, β] and can
    # never exceed β, so opening it buys a logged bias-variance move (§8.6),
    # not a free parameter
    "gamma",
    # norm_obs is derived by a §8.6 row, but from signals that are statements
    # about the TRAINED policy's state distribution — "heterogeneous stationary
    # scales", "drifting accumulator obs" — which is information the derivation
    # does not have yet. Two campaigns falsified the row in opposite directions
    # (mab #E8/#E10: signal said off, isolation measured +71.9 for ON;
    # adi_flex F36-F38: signal said on, a factorial measured a 74.6-point
    # encoding artifact that exists ONLY at on). So the row is a prior and this
    # is where it gets checked — the same standing gamma has: two values, one
    # of which the derivation already prefers.
    "norm_obs",
    # normalize_advantage is derived by no row at all — the category breadth
    # exists for. §8.3 reasons FROM it (reward norm is downgraded to a critic
    # detail because the policy step is already scale-invariant), so it is a
    # load-bearing premise that nothing exposed and nothing could check;
    # adi_flex A14 measured a +108-point main effect for the SB3 default.
    "normalize_advantage",
)
PPO_KNOBS: tuple[str, ...] = PPO_TIER_BREADTH + (
    # frozen tier: held at the derived value unless explicitly opened
    "clip_init", "max_grad_norm",
    # norm_reward sits here rather than at breadth on §8.3's own reasoning —
    # training-only, and largely redundant with normalize_advantage — and
    # because no campaign has yet moved it. It is here for reachability: a
    # derivation nothing can contradict is not one.
    "norm_reward",
    # the KL stop's granularity — per minibatch (SB3's own test) or per epoch
    # over the whole rollout. Exposure-gated (OPTIONAL_KNOBS): neither
    # granularity of a fixed-target stop steers the displacement per rollout
    # (§8.6), so it is opened only where a script implements both
    "kl_stop",
)

# knobs that are *deliberately* absent from plain-MLP train scripts — their
# absence is the arch-layer boundary at work, not template rot, so the
# unmatched-knob lint stays silent about them
OPTIONAL_KNOBS: frozenset[str] = frozenset(
    {"embed_dim", "features_dim", "channels",
     # SB3 implements one KL-stop granularity; a second is a domain's own code
     "kl_stop",
     # the VecNormalize pair is owed *conditionally* (§8.2 tier 1: when the
     # script builds the wrapper), so a domain that normalizes its own inputs
     # — or is not on SB3 at all — is missing them by design, not by rot. The
     # unconditional case already has a better home: cli_contract fails a
     # script that builds a VecNormalize and hides the flags, and duplicating
     # that here would give one violation two voices.
     # normalize_advantage is deliberately NOT here: it is PPO's own knob, so
     # every script in this family owes it.
     "norm_obs", "norm_reward"})

# one-degree-of-freedom schedule pairs: dest -> (source knob, factor).
# Applied by the driver when the train script exposes the dest — schedule
# finals are derived, never tuned, so a schedule can never invert. A study may
# change the factor (`--derive lr_final=1` holds the rate flat) but never above
# 1, which is what keeps that sentence true.
PPO_DERIVED: dict[str, tuple[str, float]] = {
    "lr_final":   ("learning_rate", 0.1),
    "clip_final": ("clip_init", 0.25),
}

# Every optuna parameter name sample_ppo can draw. Most are knob dests; the
# rest are the sampler's own coordinates (log2 axes, gamma's offset from beta,
# lambda's distance from 1). A study-declared axis is drawn under its dest's
# name, and one study holds one parameter per name, so a tier-3 dest spelled
# like one of these is refused (upstream #109). A test samples every knob at
# every tier and holds this set to exactly what it draws.
PPO_PARAM_NAMES: frozenset[str] = frozenset({
    "learning_rate", "ent_coef", "gamma_at_beta", "beta_minus_gamma",
    "one_minus_gae_lambda", "clip_init", "log2_n_steps", "n_epochs",
    "target_kl", "kl_stop", "vf_coef", "max_grad_norm", "log2_net_width",
    "net_depth", "embed_dim", "features_dim", "channels", "log2_batch_size",
    *BOOL_KNOBS,
})


# --- per-study overrides (upstream #108) ------------------------------------

# Refused as overrides because each bound is a signal, not a recommendation:
# γ's range is the problem's (β−0.05, β], and γ > β is never sampled.
_NOT_OVERRIDABLE = {
    "gamma": "gamma's range is the problem's own (beta-0.05, beta] — gamma "
             "above beta is never sampled; move --beta if the problem's beta "
             "is wrong",
}


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{text!r} is not a number") from None


def _choice_value(knob: str, text: str):
    text = text.strip()
    if knob == "kl_stop":
        if text not in KL_STOP_CHOICES:
            raise ValueError(f"kl_stop takes {KL_STOP_CHOICES}, got {text!r}")
        return text
    if knob == "target_kl":
        if text.lower() == "off":
            return TARGET_KL_OFF
        v = _number(text)
        if v <= 0:
            raise ValueError(
                f"target_kl {text} is not a target — write 'off' for no stop "
                f"(sent as {TARGET_KL_OFF:g}, which never trips)")
        return TARGET_KL_OFF if v >= TARGET_KL_OFF else v
    v = _number(text)
    if v <= 0:
        raise ValueError(f"{knob} {text} must be positive")
    if knob in ("n_epochs", "embed_dim", "features_dim"):
        if v != int(v):
            raise ValueError(f"{knob} {text} must be an integer")
        return int(v)
    return v


def _check_range(knob: str, lo: float, hi: float) -> None:
    scale = RANGE_SCALE[knob]
    if not lo < hi:
        raise ValueError(
            f"--range {knob}={lo:g},{hi:g}: LO must be below HI — a one-point "
            f"range is a pin (--train-arg {knob}=VALUE), not a search")
    if scale == "log" and lo <= 0:
        raise ValueError(f"--range {knob}: a log range needs LO > 0")
    if scale == "linear" and lo < 0:
        raise ValueError(f"--range {knob}: LO must be >= 0")
    if scale == "lambda" and not 0 < lo < hi < 1:
        raise ValueError(f"--range gae_lambda: needs 0 < LO < HI < 1 "
                         f"(drawn on a log scale of 1-lambda)")
    if scale == "pow2":
        for v in (lo, hi):
            if v < 1 or v != int(v) or int(v) & (int(v) - 1):
                raise ValueError(
                    f"--range {knob}: {v:g} is not a power of two — the "
                    f"{knob} axis is drawn on 2^k" + (
                        " (the network's width)" if knob == "net_arch" else ""))


def parse_ppo_overrides(ranges: list[str], choices: list[str],
                        derive: list[str]) -> dict:
    """``--range KNOB=LO,HI`` / ``--choices KNOB=A,B,…`` / ``--derive
    DEST=FACTOR`` → ``{"range": {…}, "choices": {…}, "derive": {…}}``, or a
    ``ValueError`` naming what is wrong.

    Choice lists are **sorted** (``off`` last): optuna keys a categorical by
    its ordered tuple, so two launches that list the same values in a
    different order would otherwise ask for two different spaces.
    """
    out: dict[str, dict] = {"range": {}, "choices": {}, "derive": {}}

    def split(flag: str, pair: str) -> tuple[str, str]:
        key, sep, value = pair.partition("=")
        key = key.strip()
        if not sep or not key or not value.strip():
            raise ValueError(f"--{flag} expects KNOB=VALUE, got {pair!r}")
        if key in _NOT_OVERRIDABLE:
            raise ValueError(f"--{flag} {key}: {_NOT_OVERRIDABLE[key]}")
        return key, value

    for pair in ranges:
        knob, value = split("range", pair)
        if knob not in RANGES:
            hint = (" — it is a categorical: use --choices" if knob in CHOICES
                    else f"; range knobs: {sorted(RANGES)}")
            raise ValueError(f"--range {knob}: not a range knob{hint}")
        if knob in out["range"]:
            raise ValueError(f"--range {knob} given twice")
        parts = value.split(",")
        if len(parts) != 2:
            raise ValueError(f"--range {knob} expects LO,HI, got {value!r}")
        lo, hi = (_number(p.strip()) for p in parts)
        _check_range(knob, lo, hi)
        if RANGE_SCALE[knob] == "pow2":
            lo, hi = int(lo), int(hi)
        out["range"][knob] = (lo, hi)
    for pair in choices:
        knob, value = split("choices", pair)
        if knob not in CHOICES:
            hint = (" — it is a range knob: use --range" if knob in RANGES
                    else f"; categorical knobs: {sorted(CHOICES)}")
            raise ValueError(f"--choices {knob}: not a categorical knob{hint}")
        if knob in out["choices"]:
            raise ValueError(f"--choices {knob} given twice")
        values = [_choice_value(knob, p) for p in value.split(",")]
        if len(set(values)) != len(values):
            raise ValueError(f"--choices {knob}: a value is listed twice")
        if len(values) < 2:
            raise ValueError(
                f"--choices {knob}: one value is a pin, not a search "
                f"(--train-arg {knob}=VALUE)")
        out["choices"][knob] = tuple(
            sorted(values, key=lambda v: (isinstance(v, str), v)))
    for pair in derive:
        dest, value = split("derive", pair)
        if dest not in PPO_DERIVED:
            raise ValueError(f"--derive {dest}: not a derived dest; derived: "
                             f"{sorted(PPO_DERIVED)}")
        if dest in out["derive"]:
            raise ValueError(f"--derive {dest} given twice")
        factor = _number(value)
        if not 0 < factor <= 1:
            raise ValueError(
                f"--derive {dest}={value}: the factor must be in (0, 1] — a "
                f"final above its init inverts the schedule (§8.2), and 1 "
                f"holds it flat")
        out["derive"][dest] = factor
    return out


def canonical_overrides(parsed: dict) -> dict[str, list[str]]:
    """The override flags as the strings a study records and compares, one per
    knob, sorted: two launches that ask for the same space in different words
    (``5e2`` and ``512``, reordered choices) record the same thing. ``repr``
    rather than a display format, because a joining worker parses the record
    back into the space it draws from."""
    def num(v, knob: str = "") -> str:
        if isinstance(v, str):
            return v
        if knob == "target_kl" and v == TARGET_KL_OFF:
            return "off"
        return repr(v)
    return {
        "range": [f"{k}={num(lo)},{num(hi)}"
                  for k, (lo, hi) in sorted(parsed["range"].items())],
        "choices": [f"{k}={','.join(num(v, k) for v in vs)}"
                    for k, vs in sorted(parsed["choices"].items())],
        "derive": [f"{k}={num(f)}" for k, f in sorted(parsed["derive"].items())],
    }


def _show(knob: str, value) -> str:
    """A space value for a human: ``off`` for the never-tripping KL target,
    ``x0.1`` for a schedule factor, ``lo..hi`` for a range, ``{…}`` for a list."""
    def num(v) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"   # the CLI's words (a declared flag)
        if knob == "target_kl" and v == TARGET_KL_OFF:
            return "off"
        return f"{v:g}" if isinstance(v, float) else str(v)
    if knob in PPO_DERIVED:
        return f"x{value:g}"
    if knob in RANGES:
        lo, hi = value
        return f"{num(lo)}..{num(hi)}"
    return "{" + ", ".join(num(v) for v in value) + "}"


def describe_axis(b: Bounds, knob: str) -> str:
    """One knob's resolved axis, the way --show-space prints it."""
    if knob in b.declared:
        return _show(knob, b.declared[knob])
    if knob in b.ranges:
        scale = {"log": "log", "linear": "uniform", "lambda": "log(1-lambda)",
                 "pow2": "2^k"}[RANGE_SCALE[knob]]
        what = "width " if knob == "net_arch" else ""
        return f"{what}{_show(knob, b.ranges[knob])} {scale}"
    if knob in b.choices:
        return _show(knob, b.choices[knob])
    if knob in b.derived:
        src, factor = b.derived[knob]
        return f"= {src} x {factor:g}" + (" (flat)" if factor == 1 else "")
    return ""


def describe_change(knob: str, change: tuple) -> str:
    """``batch_size 32..2048 -> 512..16384`` — an override, or a kept list."""
    old, new = change
    return f"{knob} {_show(knob, old)} -> {_show(knob, new)}"


@dataclass(frozen=True)
class Space:
    """One algorithm's search space: the knob dests it covers + the sampler."""

    knobs: tuple[str, ...]
    sample: Callable[..., dict[str, object]]
    tiers: dict[str, tuple[str, ...]] = field(default_factory=dict)
    derived: dict[str, tuple[str, float]] = field(default_factory=dict)
    # encode returns (params, skipped, snapped) — see encode_ppo
    encode: Callable[..., tuple[dict, list[str], dict[str, tuple]]] | None = None
    # the per-study resolution (upstream #108): bounds(**sample_kwargs,
    # overrides=...) -> Bounds, and the parser for the three override flags
    bounds: Callable[..., Bounds] | None = None
    parse_overrides: Callable[[list[str], list[str], list[str]], dict] | None = None
    # dests where a None derivation is a VALUE rather than "computed at
    # runtime", with the CLI spelling every script receives for it. §8.6
    # derives the KL stop off as target_kl=None; a script that keeps a numeric
    # parser default would otherwise run every trial with its stop on, since a
    # None is left off the command line.
    none_spelling: dict[str, object] = field(default_factory=dict)
    # every optuna parameter name ``sample`` can draw (see PPO_PARAM_NAMES)
    params: frozenset[str] = frozenset()


SPACES: dict[str, Space] = {
    "ppo": Space(
        knobs=PPO_KNOBS,
        sample=sample_ppo,
        tiers={"core": PPO_TIER_CORE,
               "breadth": PPO_TIER_BREADTH,
               "all": PPO_KNOBS},
        derived=PPO_DERIVED,
        encode=encode_ppo,
        bounds=ppo_bounds,
        parse_overrides=parse_ppo_overrides,
        none_spelling={"target_kl": TARGET_KL_OFF},
        params=PPO_PARAM_NAMES,
    ),
}
