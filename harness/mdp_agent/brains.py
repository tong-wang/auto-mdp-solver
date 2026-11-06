"""Brain backends — which host program runs the model.

A brain knows three things: how to **launch** a headless run of the
conductor skill from a prompt (argv + environment), how to **parse** its
stream into the common event log, and which caps it enforces itself. The
launcher enforces walltime and the token cap from outside on every brain,
so runs under different brains are bounded the same way.

``claude``  — Claude Code in print mode, the plugin loaded by directory.
``codex``   — Codex CLI in exec mode, the plugin's skills linked into the
              run folder's ``.agents/skills/`` and the user's config ignored
              so no installed copy of the plugin shadows them; a first line
              ``$auto-mdp-solver:mdp-solver <name>`` loads the conductor
              (both verified, codex-cli 0.159.0, 2026-11-06).
``command`` — any argv that emits one of the two stream shapes on stdout
              (``brain.stream``: ``claude`` default, or ``codex``); the
              prompt arrives in ``$MDP_AGENT_PROMPT``. The test double, and
              the hook for a host whose stream is translated by a wrapper.

Every brain can say what it needs on the host (``preflight``) so a run
fails before the manifest claims it started.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from mdp_agent.bundle import Bundle, BundleError
from mdp_agent.events import events_from_claude_line, events_from_codex_line

CONDUCTOR_SKILL = "auto-mdp-solver:mdp-solver"
PARSERS = {"claude": events_from_claude_line, "codex": events_from_codex_line}


@dataclass
class Launch:
    argv: list[str]
    env: dict[str, str]
    cwd: Path


class Brain:
    host = ""
    enforces_turns = False
    enforces_budget = False

    def __init__(self, bundle: Bundle):
        self.bundle = bundle

    def plugin_version(self) -> str | None:
        return None

    def skill_name(self) -> str:
        return CONDUCTOR_SKILL

    def invocation(self, name: str) -> str:
        """The prompt's first line: how this host is told to load the
        conductor skill for domain ``name``."""
        return f"/{self.skill_name()} {name}"

    def preflight(self) -> list[str]:
        """Problems that would make the launch meaningless; empty = go."""
        return []

    def cautions(self) -> list[str]:
        """Things a reader of the manifest should know that do not stop the
        launch; recorded under ``warnings``."""
        return []

    def prepare(self, run_dir: Path) -> None:
        """Host-specific setup inside the run folder, before launch."""

    def launch(self, prompt: str, run_dir: Path, base_env: dict[str, str]) -> Launch:
        raise NotImplementedError

    def parse(self, line: str, t: float) -> list[dict]:
        return events_from_claude_line(line, t)

    def describe(self) -> dict:
        return {"host": self.host, "model": self.bundle.brain.model,
                "tools_denied": list(self.bundle.brain.tools_denied)}


def _plugin_dir(bundle: Bundle) -> tuple[Path, dict]:
    raw = bundle.brain.plugin_dir or os.environ.get("MDP_AGENT_PLUGIN_DIR")
    if not raw:
        raise BundleError(
            f"brain.plugin_dir is required for the {bundle.brain.host} brain (or set "
            "MDP_AGENT_PLUGIN_DIR): the directory holding .claude-plugin/plugin.json"
        )
    plugin_dir = Path(raw).expanduser().resolve()
    manifest = plugin_dir / ".claude-plugin" / "plugin.json"
    if not manifest.is_file():
        raise BundleError(f"{plugin_dir} holds no .claude-plugin/plugin.json")
    if not (plugin_dir / "skills" / "mdp-solver" / "SKILL.md").is_file():
        raise BundleError(f"{plugin_dir}/skills/mdp-solver/SKILL.md is missing")
    return plugin_dir, json.loads(manifest.read_text())


def _exemplar_caution(bundle: Bundle, plugin_dir: Path) -> list[str]:
    """The skills read the shipped examples as few-shot exemplars, so a
    bundle named like one is not built, it is copied (the first real run:
    inv_single_mdp.py byte-identical to the plugin's copy). Fine for a
    scaffolding test, not evidence of anything."""
    if (plugin_dir / "skills" / "mdp-solver" / "examples" / bundle.name).is_dir():
        return [f"{bundle.name!r} is a shipped exemplar in this plugin — mdp-build "
                "will copy it, not build it; this run is scaffolding, not evidence"]
    return []


def _binary(name: str) -> list[str]:
    return [] if shutil.which(name) else [f"`{name}` is not on PATH"]


def _model_stated(bundle: Bundle, floor: str) -> list[str]:
    """A host's headless default can sit below the plugin's tested floor
    (README: Claude Code Opus 5 or above; Codex GPT-5.6 at medium or
    higher) — the first real run defaulted to Sonnet. An unattended run
    states its model and effort, so the manifest can too."""
    out = []
    if not bundle.brain.model:
        out.append(f"brain.model is unset — the host's print-mode default may sit below "
                   f"the plugin's floor ({floor}); state the model explicitly")
    if not bundle.brain.effort:
        out.append("brain.effort is unset — the host records no effort of its own, so "
                   "an unset effort is invisible in the manifest; state it explicitly")
    return out


class ClaudePrintBrain(Brain):
    """``claude -p`` with the plugin loaded from a directory. Permissions are
    bypassed: the run is unattended by definition, and isolation is the
    container's job, not the permission prompt's (AGENT_PLAN §16.3)."""

    host = "claude"
    enforces_turns = True
    enforces_budget = True

    def __init__(self, bundle: Bundle):
        super().__init__(bundle)
        self.plugin_dir, self._manifest = _plugin_dir(bundle)

    def plugin_version(self) -> str | None:
        return self._manifest.get("version")

    def skill_name(self) -> str:
        return f"{self._manifest.get('name', 'auto-mdp-solver')}:mdp-solver"

    def preflight(self) -> list[str]:
        return _binary("claude") + _model_stated(self.bundle, "Opus 5 or above")

    def cautions(self) -> list[str]:
        return _exemplar_caution(self.bundle, self.plugin_dir)

    def launch(self, prompt: str, run_dir: Path, base_env: dict[str, str]) -> Launch:
        caps = self.bundle.caps
        argv = [
            "claude", "-p", prompt,
            "--plugin-dir", str(self.plugin_dir),
            "--permission-mode", "bypassPermissions",
            "--output-format", "stream-json", "--verbose",
        ]
        if caps.max_turns:
            argv += ["--max-turns", str(caps.max_turns)]
        if caps.budget_usd:
            argv += ["--max-budget-usd", str(caps.budget_usd)]
        if self.bundle.brain.model:
            argv += ["--model", self.bundle.brain.model]
        if self.bundle.brain.effort:
            argv += ["--effort", self.bundle.brain.effort]
        if self.bundle.brain.tools_denied:
            argv += ["--disallowedTools", ",".join(self.bundle.brain.tools_denied)]
        argv += self.bundle.brain.extra_args
        env = dict(base_env)
        env.update(self.bundle.brain.env)
        return Launch(argv=argv, env=env, cwd=run_dir)

    def describe(self) -> dict:
        return {
            "host": self.host, "model": self.bundle.brain.model,
            "effort": self.bundle.brain.effort,
            "tools_denied": list(self.bundle.brain.tools_denied),
            "plugin_dir": str(self.plugin_dir), "plugin_version": self.plugin_version(),
            "skill": self.skill_name(),
        }


class CommandBrain(Brain):
    """Run ``brain.argv`` as given; it reads the prompt from
    ``$MDP_AGENT_PROMPT`` and writes Claude-shaped stream-json to stdout."""

    host = "command"

    def __init__(self, bundle: Bundle):
        super().__init__(bundle)
        if not bundle.brain.argv:
            raise BundleError("brain.argv is required for the command brain")

        try:
            self._parser = PARSERS[bundle.brain.stream]
        except KeyError:
            raise BundleError(
                f"unknown brain.stream {bundle.brain.stream!r}; known: {', '.join(sorted(PARSERS))}"
            ) from None

    def launch(self, prompt: str, run_dir: Path, base_env: dict[str, str]) -> Launch:
        env = dict(base_env)
        env.update(self.bundle.brain.env)
        env["MDP_AGENT_PROMPT"] = prompt
        return Launch(argv=list(self.bundle.brain.argv) + list(self.bundle.brain.extra_args),
                      env=env, cwd=run_dir)

    def parse(self, line: str, t: float) -> list[dict]:
        return self._parser(line, t)

    def describe(self) -> dict:
        return {"host": self.host, "model": self.bundle.brain.model,
                "effort": self.bundle.brain.effort,
                "tools_denied": list(self.bundle.brain.tools_denied),
                "argv": list(self.bundle.brain.argv), "stream": self.bundle.brain.stream}


class CodexBrain(Brain):
    """``codex exec --json`` on the run folder, approvals and sandbox bypassed
    (the container is the sandbox, as for Claude). The plugin's skills are
    linked into ``<run_dir>/.agents/skills/`` — Codex discovers them there
    under a fresh ``CODEX_HOME`` and lists them under the plugin-qualified
    name. Codex enforces no turn or budget cap of its own; walltime and
    tokens are the launcher's on every brain. A custom model provider (an
    OpenAI-compatible endpoint) is passed through ``brain.extra_args`` as
    ``-c model_provider=<id>`` against the host's config — unverified route,
    AGENT_PLAN §16.8."""

    host = "codex"

    def __init__(self, bundle: Bundle):
        super().__init__(bundle)
        self.plugin_dir, self._manifest = _plugin_dir(bundle)

    def plugin_version(self) -> str | None:
        return self._manifest.get("version")

    def skill_name(self) -> str:
        return f"{self._manifest.get('name', 'auto-mdp-solver')}:mdp-solver"

    def invocation(self, name: str) -> str:
        return f"${self.skill_name()} {name}"

    def preflight(self) -> list[str]:
        return _binary("codex") + _model_stated(self.bundle, "GPT-5.6 at medium or higher")

    def cautions(self) -> list[str]:
        out = _exemplar_caution(self.bundle, self.plugin_dir)
        caps = self.bundle.caps
        unenforced = [n for n, v in (("max_turns", caps.max_turns), ("budget_usd", caps.budget_usd)) if v]
        if unenforced:
            out.append("codex enforces no " + " or ".join(unenforced) + " of its own")
        if caps.tokens or caps.cache_read_tokens:
            out.append("codex reports usage only when the turn completes, so the tokens / "
                       "cache_read_tokens caps act after the fact on codex — walltime is the "
                       "only live cap (first codex smoke run, 2026-11-06)")
        if self.bundle.brain.tools_denied:
            out.append("codex has no per-tool deny flag: tools_denied is recorded, not enforced")
        return out

    def prepare(self, run_dir: Path) -> None:
        skills = run_dir / ".agents" / "skills"
        skills.mkdir(parents=True, exist_ok=True)
        for d in sorted((self.plugin_dir / "skills").iterdir()):
            if (d / "SKILL.md").is_file():
                link = skills / d.name
                if not link.exists():
                    link.symlink_to(d, target_is_directory=True)

    def launch(self, prompt: str, run_dir: Path, base_env: dict[str, str]) -> Launch:
        argv = [
            "codex", "exec", "--json", "--skip-git-repo-check", "--ignore-user-config",
            "--dangerously-bypass-approvals-and-sandbox",
            "-C", str(run_dir),
        ]
        if self.bundle.brain.model:
            argv += ["-m", self.bundle.brain.model]
        if self.bundle.brain.effort:
            # Codex's config key; the value is TOML, so quote it
            argv += ["-c", f'model_reasoning_effort="{self.bundle.brain.effort}"']
        argv += self.bundle.brain.extra_args
        argv.append(prompt)
        env = dict(base_env)
        env.update(self.bundle.brain.env)
        return Launch(argv=argv, env=env, cwd=run_dir)

    def parse(self, line: str, t: float) -> list[dict]:
        return events_from_codex_line(line, t)

    def describe(self) -> dict:
        return {
            "host": self.host, "model": self.bundle.brain.model,
            "effort": self.bundle.brain.effort,
            "tools_denied": list(self.bundle.brain.tools_denied),
            "tools_denied_enforced": False,
            "plugin_dir": str(self.plugin_dir), "plugin_version": self.plugin_version(),
            "skill": self.skill_name(),
        }


BRAINS: dict[str, type[Brain]] = {
    ClaudePrintBrain.host: ClaudePrintBrain,
    CodexBrain.host: CodexBrain,
    CommandBrain.host: CommandBrain,
}


def make_brain(bundle: Bundle) -> Brain:
    try:
        cls = BRAINS[bundle.brain.host]
    except KeyError:
        raise BundleError(
            f"unknown brain.host {bundle.brain.host!r}; known: {', '.join(sorted(BRAINS))}"
        ) from None
    return cls(bundle)
