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
              (both verified, codex-cli 0.159.0, 2026-11-06). Auth is the
              run's own: a fresh ``CODEX_HOME`` inside the run folder holds
              the operator's API key (``codex login --with-api-key`` from
              ``OPENAI_API_KEY``), so the user's ChatGPT login and its
              managed requirements never apply (verified 0.167.0: an env
              key alone is "Not logged in" under a fresh home, and
              ``preferred_auth_method`` is ignored).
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
import subprocess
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

    def finish(self, run_dir: Path, session_id: str | None = None) -> dict:
        """After the brain exits (however): remove what must not outlive the
        run, and return what the host's own records say about it
        (``model_reported``, ``effort_reported``, …) for the manifest.
        ``session_id`` is the host's id for this run from its init event,
        so the readback can pick this run's record out of a shared home."""
        return {}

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


def _autocompact_caution(bundle: Bundle, flag: str) -> list[str]:
    if bundle.context.autocompact_tokens:
        return [f"context.autocompact_tokens={bundle.context.autocompact_tokens:,} is passed as "
                f"{flag}: the host's own compaction, at its own moments — not at the stage "
                "seams; its effect is read off the report's cache_read profile, not assumed"]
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
        return _exemplar_caution(self.bundle, self.plugin_dir) + \
            _autocompact_caution(self.bundle, "--autocompact")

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
        if self.bundle.context.autocompact_tokens:
            # `--autocompact <auto|tokens>`: "Auto-compact window size (auto, or
            # 100k–1M tokens)" (claude --help, 2.1.319)
            argv += ["--autocompact", str(self.bundle.context.autocompact_tokens)]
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


CODEX_HOME_DIR = ".codex_home"
CODEX_KEY_VAR = "OPENAI_API_KEY"
CODEX_KEY_FILE_VAR = "OPENAI_API_KEY_FILE"


def codex_login_with_key(home: Path, key: str) -> None:
    """Store the key in ``home`` the way Codex itself does: ``codex login
    --with-api-key`` reads it from stdin, so it is on no command line and in
    no manifest. (0.167.0: "API key saved. Authentication is checked when you
    send a request.")"""
    env = dict(os.environ)
    env["CODEX_HOME"] = str(home)
    r = subprocess.run(["codex", "login", "--with-api-key"], input=key + "\n",
                       env=env, capture_output=True, text=True)
    if r.returncode != 0:
        err = (r.stderr or r.stdout).replace(key, "***").strip()
        raise BundleError(f"codex login --with-api-key failed ({r.returncode}): {err[:500]}")


def codex_reported_settings(home: Path, session_id: str | None = None) -> dict:
    """What Codex itself recorded for the run: the first ``turn_context`` of
    the rollout it wrote under ``home/sessions/`` carries the model, effort,
    approval and sandbox policies actually in force (0.167.0 shape:
    ``{"type": "turn_context", "payload": {"model", "effort",
    "approval_policy", "sandbox_policy": {"type"}}}``). The rollout is
    ``rollout-<stamp>-<thread_id>.jsonl``, so this run's is the one named
    by its ``thread.started`` id; an operator home holds other sessions
    too, and without the id the newest file is taken. Empty when no
    rollout is found — the readback is evidence, never a guess."""
    out: dict = {}
    sessions = home / "sessions"
    rollouts = sorted(sessions.rglob("rollout-*.jsonl"), key=lambda p: p.stat().st_mtime,
                      reverse=True) if sessions.is_dir() else []
    if session_id:
        rollouts = [p for p in rollouts if session_id in p.name]
    for rollout in rollouts:
        try:
            with open(rollout) as fh:
                for line in fh:
                    if '"turn_context"' not in line:
                        continue
                    d = json.loads(line)
                    if d.get("type") != "turn_context":
                        continue
                    pl = d.get("payload") or {}
                    sb = pl.get("sandbox_policy")
                    out = {"model_reported": pl.get("model"), "effort_reported": pl.get("effort"),
                           "effort_source": "codex rollout",
                           "approval_policy": pl.get("approval_policy"),
                           "sandbox_policy": (sb.get("type") if isinstance(sb, dict) else sb),
                           "rollout": str(rollout)}
                    return out
        except (OSError, ValueError):
            continue
    return out


class CodexBrain(Brain):
    """``codex exec --json`` on the run folder, approvals and sandbox bypassed
    (the container is the sandbox, as for Claude). The plugin's skills are
    linked into ``<run_dir>/.agents/skills/`` — Codex discovers them there
    and lists them under the plugin-qualified name.

    Auth is the run's own. ``prepare`` makes a fresh ``<run_dir>/.codex_home``
    and logs the operator's key into it (``OPENAI_API_KEY`` in the launcher's
    environment or ``brain.env``, or a file named by ``OPENAI_API_KEY_FILE``);
    ``launch`` points ``CODEX_HOME`` at it; ``finish`` deletes the stored key
    and reads back from Codex's own rollout which model, effort, approval and
    sandbox were in force. An operator who sets ``brain.env.CODEX_HOME``
    explicitly supplies a home with its own login instead (recorded as auth
    "home"): then that account's managed requirements apply, and a ChatGPT
    plan rejects API-only models (author's run, 2026-11-06).

    Codex enforces no turn or budget cap of its own; walltime and tokens are
    the launcher's on every brain. A custom model provider (an
    OpenAI-compatible endpoint) is passed through ``brain.extra_args`` as
    ``-c model_provider=<id>`` — unverified route, AGENT_PLAN §16.8."""

    host = "codex"

    def __init__(self, bundle: Bundle):
        super().__init__(bundle)
        self.plugin_dir, self._manifest = _plugin_dir(bundle)
        env = bundle.brain.env
        self.codex_home_override = env.get("CODEX_HOME")
        self._key_source = None
        if env.get(CODEX_KEY_VAR) or os.environ.get(CODEX_KEY_VAR):
            self._key_source = CODEX_KEY_VAR
        elif env.get(CODEX_KEY_FILE_VAR) or os.environ.get(CODEX_KEY_FILE_VAR):
            self._key_source = CODEX_KEY_FILE_VAR
        self.auth = "home" if self.codex_home_override else ("apikey" if self._key_source else None)

    def _key(self) -> str:
        env = self.bundle.brain.env
        if self._key_source == CODEX_KEY_VAR:
            return (env.get(CODEX_KEY_VAR) or os.environ.get(CODEX_KEY_VAR) or "").strip()
        path = env.get(CODEX_KEY_FILE_VAR) or os.environ.get(CODEX_KEY_FILE_VAR) or ""
        try:
            return Path(path).expanduser().read_text().strip()
        except OSError as e:
            raise BundleError(f"{CODEX_KEY_FILE_VAR}={path}: {e}") from None

    def codex_home(self, run_dir: Path) -> Path:
        return Path(self.codex_home_override).expanduser() if self.codex_home_override \
            else run_dir / CODEX_HOME_DIR

    def plugin_version(self) -> str | None:
        return self._manifest.get("version")

    def skill_name(self) -> str:
        return f"{self._manifest.get('name', 'auto-mdp-solver')}:mdp-solver"

    def invocation(self, name: str) -> str:
        return f"${self.skill_name()} {name}"

    def preflight(self) -> list[str]:
        out = _binary("codex") + _model_stated(self.bundle, "GPT-5.6 at medium or higher")
        if self.auth is None:
            out.append(
                f"codex runs under a fresh CODEX_HOME in the run folder, so no login of the "
                f"launching user applies: supply the key as {CODEX_KEY_VAR} (or a file path in "
                f"{CODEX_KEY_FILE_VAR}) in the environment or brain.env, or set brain.env.CODEX_HOME "
                "to a home that holds a login"
            )
        return out

    def cautions(self) -> list[str]:
        out = _exemplar_caution(self.bundle, self.plugin_dir)
        out += _autocompact_caution(self.bundle, "-c model_auto_compact_token_limit")
        if self.auth == "apikey":
            out.append(f"codex auth: the key is stored in {CODEX_HOME_DIR}/auth.json for the run by "
                       "`codex login --with-api-key` and removed when the launcher finishes — a "
                       "launcher killed from outside leaves it there")
        elif self.auth == "home":
            out.append(f"codex auth: brain.env.CODEX_HOME={self.codex_home_override} — that login's "
                       "managed requirements apply, and a ChatGPT plan rejects API-only models")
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
        if self.auth == "apikey":
            home = self.codex_home(run_dir)
            home.mkdir(parents=True, exist_ok=True)
            if not (home / "auth.json").is_file():
                codex_login_with_key(home, self._key())

    def finish(self, run_dir: Path, session_id: str | None = None) -> dict:
        home = self.codex_home(run_dir)
        facts = codex_reported_settings(home, session_id)
        if self.auth == "apikey":
            for name in ("auth.json", "auth.json.lock", "auth.lock"):
                (home / name).unlink(missing_ok=True)
        return facts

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
        if self.bundle.context.autocompact_tokens:
            # the config key this version carries (codex-cli 0.167.0 binary);
            # the token count at which Codex compacts the thread
            argv += ["-c", f"model_auto_compact_token_limit={self.bundle.context.autocompact_tokens}"]
        argv += self.bundle.brain.extra_args
        argv.append(prompt)
        env = dict(base_env)
        env.update(self.bundle.brain.env)
        env["CODEX_HOME"] = str(self.codex_home(run_dir))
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
            "auth": self.auth,  # apikey: the run's own fresh home | home: brain.env.CODEX_HOME
            "codex_home": self.codex_home_override or CODEX_HOME_DIR,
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
