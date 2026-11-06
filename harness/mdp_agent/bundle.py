"""The job spec: ``job.json`` beside a domain folder holding the four files.

Validation here is structural and cheap — the pipeline's own entry gate
(``mdp_stage --for build``) re-derives the freeze at launch, so this module
never records a verdict it could only copy."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

DRAFT_RUNPLAN = "{name}.runplan.draft.json"
# The web is allowed during mdp-build (benchmark sources, policy-class
# vocabulary — written from the mathematics, never from fetched code) and
# forbidden from mdp-solve on; the prompt states that rule, every web call is
# tagged with the stage it fell in, and `web_in_solve` is the paper's
# protocol-violation count. What is denied outright is the shell's way of
# pulling code in: the host's permission-rule syntax, matched on the command.
DEFAULT_TOOLS_DENIED = (
    "Bash(curl *)", "Bash(wget *)", "Bash(git clone *)", "Bash(git fetch *)",
    "Bash(git pull *)", "Bash(pip install *)", "Bash(pip3 install *)",
    "Bash(uv pip install *)", "Bash(npm install *)",
)
STALL_FILE = "STALL.md"

_DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*$")
_UNIT = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}


class BundleError(ValueError):
    """The bundle does not validate; the message names the first problem."""


def parse_duration(value) -> float:
    """``"90m"`` / ``"4h"`` / ``"3600s"`` / ``3600`` → seconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value <= 0:
            raise BundleError(f"a duration must be positive, got {value!r}")
        return float(value)
    m = _DURATION.match(str(value))
    if not m:
        raise BundleError(
            f"unreadable duration {value!r}: use seconds or a number with s/m/h/d"
        )
    secs = float(m.group(1)) * _UNIT[m.group(2)]
    if secs <= 0:
        raise BundleError(f"a duration must be positive, got {value!r}")
    return secs


def format_duration(seconds: float) -> str:
    s = int(round(seconds))
    if s % 3600 == 0:
        return f"{s // 3600}h"
    if s % 60 == 0:
        return f"{s // 60}m"
    return f"{s}s"


@dataclass
class Caps:
    """What binds the run. The launcher enforces walltime and tokens from
    outside on every brain; turns and budget are passed to brains that
    enforce them natively. ``compute_preapproved`` replaces the skills'
    >30-minute ask; ``escalation_rounds`` is the draft run plan's budget
    restated so the manifest carries it."""

    walltime_s: float
    tokens: int | None = None            # fresh tokens: input + output + cache_create
    cache_read_tokens: int | None = None  # context re-read per call, summed
    budget_usd: float | None = None
    max_turns: int | None = None
    compute_preapproved_s: float | None = None
    escalation_rounds: int | None = None
    cores: int | None = None

    def as_dict(self) -> dict:
        return {
            "walltime": format_duration(self.walltime_s),
            "tokens": self.tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "budget_usd": self.budget_usd,
            "max_turns": self.max_turns,
            "compute_preapproved": (
                None if self.compute_preapproved_s is None
                else format_duration(self.compute_preapproved_s)
            ),
            "escalation_rounds": self.escalation_rounds,
            "cores": self.cores,
        }


@dataclass
class BrainSpec:
    """Which host program runs the model. ``host`` selects the brain class;
    the rest is passed through to it."""

    host: str = "claude"
    model: str | None = None
    plugin_dir: str | None = None
    argv: list[str] = field(default_factory=list)
    extra_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    stream: str = "claude"  # which stream shape a ``command`` brain emits
    effort: str | None = None  # reasoning effort, as the host names it
    rates: dict[str, float] | None = None  # USD per M tokens, for a cost estimate when the host reports none
    tools_denied: list[str] = field(default_factory=lambda: list(DEFAULT_TOOLS_DENIED))


@dataclass
class ContextSpec:
    """What the brain carries between calls — the cost driver on every
    route (secretary on both hosts: ~22–28 M cache-read tokens over 90–131
    calls, ~240 k per call). Both knobs are recorded in the manifest and
    the report so rows with and without can be compared."""

    lean_reading: bool = False  # prompt rule: read only the slices the op names
    autocompact_tokens: int | None = None  # the host's auto-compaction window; None = host default

    def as_dict(self) -> dict:
        return {"lean_reading": self.lean_reading, "autocompact_tokens": self.autocompact_tokens}


@dataclass
class Bundle:
    root: Path
    name: str
    variant: str
    caps: Caps
    brain: BrainSpec
    notes: str = ""
    context: ContextSpec = field(default_factory=ContextSpec)

    @property
    def domain_dir(self) -> Path:
        return self.root / self.name

    @property
    def schema(self) -> Path:
        return self.domain_dir / f"{self.name}_schema.json"

    @property
    def signoff(self) -> Path:
        return self.domain_dir / f"{self.name}.signoff.json"

    @property
    def restatement(self) -> Path:
        return self.domain_dir / f"{self.name}.restatement.md"

    @property
    def draft_runplan(self) -> Path:
        return self.domain_dir / DRAFT_RUNPLAN.format(name=self.name)

    def required_files(self) -> list[Path]:
        return [self.schema, self.signoff, self.restatement, self.draft_runplan]


def _int_or_none(raw: dict, key: str, what: str):
    v = raw.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
        raise BundleError(f"{what}.{key} must be a positive integer, got {v!r}")
    return v


def _caps(raw: dict) -> Caps:
    if "walltime" not in raw:
        raise BundleError("caps.walltime is required (e.g. \"4h\")")
    budget = raw.get("budget_usd")
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (int, float)) or budget <= 0):
        raise BundleError(f"caps.budget_usd must be a positive number, got {budget!r}")
    pre = raw.get("compute_preapproved")
    return Caps(
        walltime_s=parse_duration(raw["walltime"]),
        tokens=_int_or_none(raw, "tokens", "caps"),
        cache_read_tokens=_int_or_none(raw, "cache_read_tokens", "caps"),
        budget_usd=None if budget is None else float(budget),
        max_turns=_int_or_none(raw, "max_turns", "caps"),
        compute_preapproved_s=None if pre is None else parse_duration(pre),
        escalation_rounds=(
            None if raw.get("escalation_rounds") is None
            else _nonneg_int(raw["escalation_rounds"], "caps.escalation_rounds")
        ),
        cores=_int_or_none(raw, "cores", "caps"),
    )


def _nonneg_int(v, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise BundleError(f"{what} must be a non-negative integer, got {v!r}")
    return v


def _brain(raw: dict) -> BrainSpec:
    host = raw.get("host", "claude")
    if not isinstance(host, str) or not host:
        raise BundleError("brain.host must be a non-empty string")
    for key in ("argv", "extra_args", "tools_denied"):
        v = raw.get(key, [])
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise BundleError(f"brain.{key} must be a list of strings")
    env = raw.get("env", {})
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
        raise BundleError("brain.env must map strings to strings")
    stream = raw.get("stream", "claude")
    if not isinstance(stream, str) or not stream:
        raise BundleError("brain.stream must be a non-empty string")
    effort = raw.get("effort")
    if effort is not None and (not isinstance(effort, str) or not effort):
        raise BundleError("brain.effort must be a non-empty string when set")
    model = raw.get("model")
    if model is not None and (not isinstance(model, str) or not model):
        raise BundleError("brain.model must be a non-empty string when set")
    rates = raw.get("rates")
    if rates is not None:
        keys = {"input", "output", "cache_read", "cache_create"}
        if (not isinstance(rates, dict) or set(rates) - keys
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
                           for v in rates.values())):
            raise BundleError(
                "brain.rates must map input/output/cache_read/cache_create to USD per million tokens"
            )
        rates = {k: float(v) for k, v in rates.items()}
    return BrainSpec(
        host=host,
        model=raw.get("model"),
        plugin_dir=raw.get("plugin_dir"),
        argv=list(raw.get("argv", [])),
        extra_args=list(raw.get("extra_args", [])),
        env=dict(env),
        stream=stream,
        effort=effort,
        rates=rates,
        tools_denied=list(raw["tools_denied"]) if "tools_denied" in raw else list(DEFAULT_TOOLS_DENIED),
    )


def _context(raw: dict) -> ContextSpec:
    unknown = set(raw) - {"lean_reading", "autocompact_tokens"}
    if unknown:
        raise BundleError(f"job.context: unknown keys {sorted(unknown)}")
    lean = raw.get("lean_reading", False)
    if not isinstance(lean, bool):
        raise BundleError("job.context.lean_reading must be true or false")
    auto = raw.get("autocompact_tokens")
    if auto is not None and (isinstance(auto, bool) or not isinstance(auto, int) or auto <= 0):
        raise BundleError("job.context.autocompact_tokens must be a positive integer (tokens)")
    return ContextSpec(lean_reading=lean, autocompact_tokens=auto)


def load_bundle(path: str | Path) -> Bundle:
    """Read and validate a bundle folder. Raises ``BundleError`` on the first
    problem; the message is meant for a human reading a scheduler log."""
    root = Path(path).resolve()
    job_path = root / "job.json"
    if not job_path.is_file():
        raise BundleError(f"{root} holds no job.json")
    try:
        raw = json.loads(job_path.read_text())
    except (OSError, ValueError) as exc:
        raise BundleError(f"job.json unreadable: {type(exc).__name__}: {exc}") from exc
    if not isinstance(raw, dict):
        raise BundleError("job.json must hold an object")
    name = raw.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise BundleError(
            f"job.name must be a lowercase identifier (the domain name), got {name!r}"
        )
    variant = raw.get("variant", "frozen")
    if not isinstance(variant, str) or not variant:
        raise BundleError("job.variant must be a non-empty string")
    caps_raw = raw.get("caps")
    if not isinstance(caps_raw, dict):
        raise BundleError("job.caps is required")
    brain_raw = raw.get("brain", {})
    if not isinstance(brain_raw, dict):
        raise BundleError("job.brain must be an object")
    context_raw = raw.get("context", {})
    if not isinstance(context_raw, dict):
        raise BundleError("job.context must be an object")
    bundle = Bundle(
        root=root, name=name, variant=variant, caps=_caps(caps_raw),
        brain=_brain(brain_raw), notes=str(raw.get("notes", "")),
        context=_context(context_raw),
    )
    if not bundle.domain_dir.is_dir():
        raise BundleError(f"domain folder {bundle.domain_dir} does not exist")
    for f in bundle.required_files():
        if not f.is_file():
            raise BundleError(f"required file missing: {f.relative_to(root)}")
    for f in (bundle.signoff, bundle.draft_runplan):
        try:
            doc = json.loads(f.read_text())
        except ValueError as exc:
            raise BundleError(f"{f.name} is not JSON: {exc}") from exc
        if not isinstance(doc, dict):
            raise BundleError(f"{f.name} must hold an object")
    plan = json.loads(bundle.draft_runplan.read_text())
    for key in ("target", "target_kind", "strategy", "escalation_budget"):
        if key not in plan:
            raise BundleError(f"{bundle.draft_runplan.name} lacks {key!r}")
    if (bundle.domain_dir / STALL_FILE).exists():
        raise BundleError(
            f"{bundle.name}/{STALL_FILE} exists in the bundle — a stale stall "
            "marker would be read as this run's"
        )
    return bundle
