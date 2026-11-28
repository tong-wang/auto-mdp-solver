# mdp_tuning

Domain-generic hyperparameter tuning for spec-conformant MDP domains — the
tuning sibling of `mdp_conformance`. Any domain that follows
`MDP_PROJECT_SPEC.md`'s script conventions can be tuned with **zero
per-domain code**.

## Why this is generic

Hand-written per-domain grid searches encode per-problem judgment (which
knobs, which values). This harness removes that judgment in three ways:

1. **Algorithm-level search space** (`spaces.py`): broad, RL-Baselines3-Zoo
   style ranges over PPO's knobs, defined once for *all* domains. Judgment
   about ranges is made once per algorithm, not per problem — as the
   **default**: a study can move it (below). Knobs are grouped
   into three budget tiers by how much spec §8.6's L1 derivation already knows:
   `core` corrects the knobs whose derived value is a real guess
   (`learning_rate`, `net_arch` width, `n_steps`, `ent_coef`, `gae_lambda`,
   `n_epochs`), `breadth` opens what the derivation does not produce or only
   bounds (`net_arch` depth, `batch_size`, `vf_coef`, `gamma`, `norm_obs`,
   `normalize_advantage`, `target_kl`), and `all` adds the frozen ones
   (`clip_init`, `max_grad_norm`, `norm_reward`, and `kl_stop` where a script
   exposes it). Schedule finals are never tuned — `lr_final` and `clip_final`
   are derived from the tuned inits (§8.2), so a schedule cannot invert.
2. **CLI introspection**: the spec mandates `_build_arg_parser()` in every
   train/eval script (§8.2), so the harness imports the domain's scripts,
   reads their real CLIs, and tunes exactly the knobs the domain exposes —
   skipping the rest. Fixed `--train-arg KEY=VALUE` overrides are validated
   the same way, and shared settings (e.g. `observation_mode`) are
   auto-forwarded to the eval script. "Skipping the rest" is also how a study
   can quietly search a smaller space than it was asked for, so **naming a tier
   makes the skip fatal**: pass `--knobs` explicitly (or `--strict-knobs`) and
   an in-tier knob with no matching dest aborts the launch instead of warning
   once. `--show-space` reports the same thing without launching.
3. **Optuna TPE**: where to sample next is model-based, not hand-picked.
   Studies live in sqlite under `{domain}/results/tuning/`, so interrupted
   sweeps resume with their full history.

Each trial shells out to the domain's own `{prefix}_{algo}_train.py` →
locates the saved model → `{prefix}_{algo}_eval.py` → reads the eval TSV.
The objective is a TSV column: `--metric NAME`, or auto — the first `*_mean`
column in header order, which spec §9.3 fixes as the domain's primary
objective. Add `--minimize` when that objective is lower-is-better.

## Usage

```bash
# from the repo root, using the project venv
python -m mdp_tuning plugin/skills/mdp-solver/examples/inv_single -s simple --metric cost_total_mean \
    --n-trials 25 --total-timesteps 200000 --eval-seeds 500

# what would be tuned, no training — plus the two things that otherwise only
# surface at launch: which tiers this script can actually reach, and whether
# trial 0 would really be the L1 centre
python -m mdp_tuning plugin/skills/mdp-solver/examples/inv_single --show-space
#   tier reach : core ok  |  breadth BLOCKED(vf_coef)  |  all BLOCKED(vf_coef, ...)
#   warm start : trial 0 = L1 ROUNDED to the grid — ent_coef 0.0->1e-08
# best trials so far
python -m mdp_tuning plugin/skills/mdp-solver/examples/inv_single -s simple --summary-only
```

Domains may ship a thin `{domain}_ppo_tune.py` wrapper that pre-fills
domain-appropriate defaults.

## Requirements on the domain

- `{prefix}_{algo}_train.py` with `_build_arg_parser()` exposing at least
  `--scenario_name`, `--total_timesteps`, `--outdir` (spec §8.2/§8.4).
- `{prefix}_{algo}_eval.py` with `_build_arg_parser()` exposing
  `--model-path`, `--outfile`, and an episode-count flag (`--n-seeds` per
  spec §9.1; `--episodes` accepted for legacy scripts).
- The eval TSV has one header row and numeric metric columns (§9.3).

Those three are the hard minimum this harness cannot run without. The full
tier-1 surface it expects — and the check that reports it before a study is
ever launched — is spec §8.2 and `mdp_conformance`'s `scripts.cli_contract`.

**Warm start.** Trial 0 is enqueued as the train script's own defaults, so the
study measures what tuning adds over the L1 centre (§8.6). The space is a grid,
so a default off it (`n_steps` 2560, an `ent_coef` of exactly 0) is **snapped to
its nearest representable neighbour** — dropping it would hand the knob to the
sampler and put trial 0 an unbounded distance from L1, where a rounding step is
bounded by the grid. Every move is named in `--show-space`, in the launch
banner, and in the study's `warm_start_snapped` attribute, so a study is never
read as a Δ(L2−L1) it did not measure. Values the space refuses *on purpose* —
γ > β, an `n_steps` under the rollout floor, a channel stack — are not rounded;
they are signals, and they still skip.

**The space a study draws from.** The defaults are the space below, with
one that follows the domain: `batch_size` tops out at rollout/8 (spec §8.6's
band) of the largest rollout a trial can have, never below 512.

| knob | default | how drawn |
|---|---|---|
| `learning_rate` | 1e-5 … 3e-3 | log |
| `ent_coef` | 1e-8 … 0.1 | log |
| `vf_coef` | 0.2 … 1.0 | uniform |
| `gae_lambda` | 0.8 … 0.9995 | log of 1−λ |
| `n_steps` | 256 … 4096 (raised by the rollout floor) | 2^k |
| `batch_size` | 32 … max(512, rollout/8), capped at the trial's rollout | 2^k |
| `net_arch` | width 32 … 256 × depth 2 … 4 (depth at `breadth`) | 2^k |
| `n_epochs` | {1, 2, 3, 4, 10} | choice |
| `target_kl` | {0.01, 0.02, 0.03, 0.05, off} — off is sent as 1000, which never trips | choice |
| `clip_init` | {0.1, 0.2, 0.3, 0.4} | choice |
| `max_grad_norm` | {0.3, 0.5, 1, 5} | choice |
| `kl_stop` | {minibatch, epoch} | choice |
| `lr_final`, `clip_final` | `learning_rate` × 0.1, `clip_init` × 0.25 | derived |

A campaign whose own findings have moved its centre past those ranges moves
them for one study, when it creates it (upstream #108):

```bash
python -m mdp_tuning <domain> -s <scenario> --knobs all \
    --range batch_size=512,16384 --range learning_rate=1e-6,3e-4 \
    --choices n_epochs=1,2,4,8 --choices clip_init=0.05,0.1,0.2 \
    --derive lr_final=1 --derive clip_final=1 --show-space
```

`--range KNOB=LO,HI` takes the numeric knobs (powers of two for `n_steps`,
`batch_size` and the `net_arch` width), `--choices KNOB=A,B,…` the
categoricals (`target_kl` takes `off`), `--derive DEST=FACTOR` a schedule
ratio in (0, 1] — 1 holds the schedule flat, above 1 is refused. The overrides
go on the study record (a joining worker refuses a flag that contradicts it),
on every trial (`space_overrides`), in `--show-space` and in the launch banner
(`OVERRIDDEN batch_size 32..2048 -> 512..16384`), and trial 0 is encoded
against the overridden space. An override on a knob the study does not search
fails the launch. γ's range is not overridable — γ > β stays a refusal, as do
an `n_steps` under the rollout floor and a minibatch above the rollout. A
categorical a study has already drawn from keeps its list (optuna refuses a
change within a study, on the first suggest): a study resumed after a default
list moved reports it as `KEPT` and goes on with its own, and a `--choices`
that contradicts it is refused at launch.

**Reference trials.** `--enqueue KNOB=V,KNOB=V,…` (repeatable) enqueues a
named configuration when the study is created, after trial 0 — or as trial 0
with `--no-warm-start`, for a continuation whose incumbent is not the script's
L1 — and scores it like any trial; its row carries `reference`. A reference
names every knob the study searches, only those, and must sit exactly on the
space: a value the space would round is refused, since a rounded recipe is a
different one. List values keep their commas (`net_arch=256,256,n_epochs=2`).
Each trial also records `lr_x_n_epochs`, the share of the displacement per
rollout (§8.6) that the two knobs confound when a study searches both.

**Study-declared axes** (upstream #109). `--search-arg DEST=A,B,…`
(repeatable) is the searching twin of `--train-arg`: it searches a train-script
argument that is no knob of the space, such as a tier-3 lever the campaign has
measured, as a categorical axis of this study alone. The family space does not
grow.

```bash
python -m mdp_tuning <domain> --knobs core \
    --search-arg adv_norm=minibatch,rollout \
    --enqueue learning_rate=3.5e-5,n_epochs=2,adv_norm=rollout --show-space
#   tunable  (N+1): learning_rate, ..., adv_norm [study-declared]
#   DECLARED   adv_norm {minibatch, rollout} — study-declared (tier 3: the
#              escalation entry tags its layer) ...
```

The axis is checked at launch against the script's own parser: the dest
exists, each value passes its `type` and `choices`, and a boolean flag
(`true,false`) can receive both values. The derivation's value for the dest
(`_L1_DERIVED`, else the parser default) must be listed, since trial 0 is the
derivation; that check lapses under `--no-warm-start`. It is refused for a
knob of the space or a derived final (use `--choices` / `--range` /
`--derive`), for a dest `--train-arg` or `--fix` also names, for the
study-level and identity dests (`scenario_name`, `total_timesteps`, `outdir`,
`seed`, `tag`), `n_envs` and the diagnostic outputs, for a list-valued dest,
and for a list of one value. It is drawn after the family's knobs, so a study
without one draws what it drew before. The drawn value goes on the trial's
command line, and to the eval script when it takes the same dest. The axis is
recorded on the study in the parser's own reading (`1e-3` and `0.001` are one
spelling), on every trial (`space_overrides`), and in `--show-space` and the
banner; a reference trial names it. A `--n-trials` study, which has no record,
is refused if it is resumed with other axes than it was created with. The
harness cannot tell which layer the argument moves, so the escalation entry
tags it.

**Parallel workers.** Several workers on one study (same `--study-name` and
`--storage`, different `--seed`) share the table, and TPE models its COMPLETE
rows only: every worker that draws against the same completed rows fits the
same model and proposes its mode. A wave of twelve workers started minutes
apart then trains one configuration twelve times, the sampler seeds moving
only which candidates are scored. Pass **`--constant-liar` on every worker of
a parallel launch**: a RUNNING trial then counts as an observation at the worst
value seen until its real score lands, each draw is written to the storage
before the next worker draws, and each worker sees the earlier proposals
marked bad and goes elsewhere. It is off by default because the sampler is not
persisted with the study — the default fixes whether a study's draws can be
reproduced from its seed, and studies drawn before the flag existed were drawn
without it. The lie is only ever about RUNNING rows, so one worker samples the
same either way. Two things the flag does not change: workers must still start
far enough apart for a draw to reach the storage (seconds; stagger them —
except under `--max-trials`, whose lock holds through the draw), and a draw is
guided by however many completed trials exist — the liar spreads a wave, it
does not sharpen it.

**Study-wide budget.** `--n-trials k` is optuna's own count of the trials
*this worker* runs, so W workers pre-assign k trials to each, and a worker that
draws slow configurations still owes its k after the rest have exited —
observed as five of twelve workers idle on day 3 of a 2048 study while the slow
worker's last trial had not been asked for. **`--max-trials N`** makes the
budget the study's: every worker takes the next trial whenever it is free,
until the study holds N trials that did not FAIL — first come, first served.
The count, the ask and the draw sit under one lock beside the storage, so the
study never overshoots N, a worker launched after it is full runs nothing, and
workers need no stagger (`MaxTrialsCallback` would not do: it checks at trial
end only).

```bash
# 12 workers on one GPU, one study of 36 trials — the same line on every worker
for w in $(seq 1 12); do
  python -m mdp_tuning <domain> -s <scenario> --study-name s --max-trials 36 \
    --seed $((41 + w)) --constant-liar --total-timesteps 60000000 &
done
```

The launch that creates the study **records its settings on the study** —
scenario, knob tier, `--fix`, `--train-arg` / `--eval-arg`, the space
overrides, declared axes and reference trials, `--total-timesteps`, `--eval-seeds`, metric,
`--constant-liar`, N, the FAIL cap — and its `--seed` as the study's **seed
base: trial n trains on
`base + n`**, whichever worker runs it. A later worker takes the record's
settings and refuses a flag that contradicts it; its own `--seed` seeds only
its sampler. Every trial records its training seed and where it ran (host, pid,
`CUDA_VISIBLE_DEVICES` — the device is the worker's, inherited by the train
subprocess). A study launched with `--n-trials` is not adopted: its trials
trained on per-worker seeds that `base + n` cannot describe.

Two stops keep a shared budget finite. FAIL does not count toward N, so an
unscored crash is redrawn — and the study takes no new trial once it holds
**`--max-fails`** (default 5) FAIL rows. And a worker stops after
**`--max-consecutive-crashes`** (default 3) crashed trials in a row, FAILED or
PRUNED: first come, first served hands the most trials to the fastest
worker, and a worker on a broken device is fast — after the first completion
each of its crashes is a PRUNED row that counts toward N. `--timeout` is
per worker: no new trial starts after that many seconds from the worker's own
launch.

**Pools across studies.** Repeat `--study-name` and one worker serves several
budgeted studies of one storage: when free it takes the next trial of
whichever study has the largest share of its budget left (ties by join
order), which keeps paired studies at the same stage, and it exits when every
joined study holds its N. It keeps one sampler per study, seeded from its
`--seed` and the study's name, so it does not replay the same random-startup
draws in every study it serves. A per-study budget fixes idle workers inside one
study; only a pool fixes them across studies — a campaign's narrow-network
study had five workers exit with nothing left while its wide twin still had
nine trials unasked. Each trial runs with its own study's recorded settings, so
a pool worker carries no per-study flag and refuses a study with no record.
`--create-only` creates and records one study, enqueues its warm start, and
exits:

```bash
for c in 64 128; do
  python -m mdp_tuning <domain> -s <scenario> --study-name w$c --max-trials 36 \
    --seed 42 --constant-liar --train-arg channels=$c --create-only
done
for w in $(seq 1 24); do
  python -m mdp_tuning <domain> --study-name w64 --study-name w128 --seed $((41 + w)) &
done
```

The lock decides where a study's workers can run. `sqlite:///…` takes an
`flock` beside the database: workers on **one host** (sqlite itself is unsafe
across hosts on a shared filesystem). `journal:///…` takes an O_EXCL lock file
beside the journal — the protocol optuna's journal lock uses on NFS: workers on
**several hosts** sharing one filesystem, no database server needed. Any other
storage is refused under `--max-trials`: without a shared lock, two workers
that finish at once both start a trial and the study overshoots N by up to
W−1.

Crashed trials (e.g. NaN policy divergence at aggressive learning rates) are
**told PRUNED** rather than FAIL. TPE ranks a pruned trial below every
completed one, so the region lands in its "bad" split and is repelled; a FAIL
row carries no signal, so TPE would happily resample the divergent region —
observed as 8 consecutive failures next to a high-scoring trial before crashes
were kept in the model. A PRUNED row carries no value, so nothing that ranks
by value can pick it: not `best_trial`, not the summary, not a top-k funnel
over COMPLETE rows. Its `failed` user attribute says why it crashed.

Earlier versions scored the crash at the study's worst completed value
instead, and with one completed trial that value *is* the best one: the
stand-in tied the study's best, sat in TPE's good split once the random start
ended and pulled three draws toward a configuration that never trained, and a
top-3 funnel would have taken a row with no model (upstream #103). A study
written before the change keeps those rows — COMPLETE, with `failed` set —
and the summary leaves them out; a consumer of your own that ranks COMPLETE
rows should too.

A crash **before any trial has completed** is FAILED instead (upstream #76):
then a broken script is likelier than a bad configuration, and FAIL is redrawn
and capped rather than spent from the budget, so a fixed script relaunched on
the same study still has all N trials. The rule covers a crash in *training*;
an eval or scoring crash ends its trial FAILED at any point in the study,
which is why a study-wide budget caps FAIL rows.

## Limitations / future work

- **No mid-trial pruning yet.** Train scripts are single-shot subprocesses,
  so Hyperband/median pruning has nowhere to report from. Once train scripts
  support periodic-eval callbacks, wiring Optuna's pruners in makes cheap
  trials cheaper still.
- One algorithm space so far (`ppo`, used for PPO/MaskablePPO). Add entries
  to `spaces.SPACES` for new algorithms.
- **A worker killed mid-trial leaves its trial RUNNING**, and under
  `--max-trials` a RUNNING row counts toward N, so the study ends one trial
  short. Mark it FAIL to have it redrawn —
  `optuna.load_study(study_name=…, storage=…).tell(<number>, state=optuna.trial.TrialState.FAIL)`.
  optuna's storage heartbeat would do this automatically and is not wired in.
- The study record is fixed at creation: a budget cannot be raised on a live
  study, only continued in a new one.
