"""Brain backends — which host program runs the model.

A brain knows three things: how to **launch** a headless run of the
conductor skill from a prompt (argv + environment), how to **parse** its
stream into the common event log, and which caps it enforces itself. The
launcher enforces walltime and the token cap from outside on every brain,
so runs under different brains are bounded the same way.

``claude``  — Claude Code in print mode, the plugin loaded by directory.
``command`` — any argv that emits the Claude stream shape on stdout; the
              prompt arrives in ``$MDP_AGENT_PROMPT``. The test double, and
              the hook for a host whose stream is translated by a wrapper.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from mdp_agent.bundle import Bundle, BundleError
from mdp_agent.events import events_from_claude_line

CONDUCTOR_SKILL = "auto-mdp-solver:mdp-solver"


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

    def launch(self, prompt: str, run_dir: Path, base_env: dict[str, str]) -> Launch:
        raise NotImplementedError

    def parse(self, line: str, t: float) -> list[dict]:
        return events_from_claude_line(line, t)

    def describe(self) -> dict:
        return {"host": self.host, "model": self.bundle.brain.model}


class ClaudePrintBrain(Brain):
    """``claude -p`` with the plugin loaded from a directory. Permissions are
    bypassed: the run is unattended by definition, and isolation is the
    container's job, not the permission prompt's (AGENT_PLAN §16.3)."""

    host = "claude"
    enforces_turns = True
    enforces_budget = True

    def __init__(self, bundle: Bundle):
        super().__init__(bundle)
        raw = bundle.brain.plugin_dir or os.environ.get("MDP_AGENT_PLUGIN_DIR")
        if not raw:
            raise BundleError(
                "brain.plugin_dir is required for the claude brain (or set "
                "MDP_AGENT_PLUGIN_DIR): the directory holding .claude-plugin/plugin.json"
            )
        self.plugin_dir = Path(raw).expanduser().resolve()
        manifest = self.plugin_dir / ".claude-plugin" / "plugin.json"
        if not manifest.is_file():
            raise BundleError(f"{self.plugin_dir} holds no .claude-plugin/plugin.json")
        self._manifest = json.loads(manifest.read_text())

    def plugin_version(self) -> str | None:
        return self._manifest.get("version")

    def skill_name(self) -> str:
        return f"{self._manifest.get('name', 'auto-mdp-solver')}:mdp-solver"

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
        argv += self.bundle.brain.extra_args
        env = dict(base_env)
        env.update(self.bundle.brain.env)
        return Launch(argv=argv, env=env, cwd=run_dir)

    def describe(self) -> dict:
        return {
            "host": self.host, "model": self.bundle.brain.model,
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

    def launch(self, prompt: str, run_dir: Path, base_env: dict[str, str]) -> Launch:
        env = dict(base_env)
        env.update(self.bundle.brain.env)
        env["MDP_AGENT_PROMPT"] = prompt
        return Launch(argv=list(self.bundle.brain.argv) + list(self.bundle.brain.extra_args),
                      env=env, cwd=run_dir)

    def describe(self) -> dict:
        return {"host": self.host, "model": self.bundle.brain.model,
                "argv": list(self.bundle.brain.argv)}


BRAINS: dict[str, type[Brain]] = {
    ClaudePrintBrain.host: ClaudePrintBrain,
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
