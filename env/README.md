# `env/` — a reference host for agent mode

A container image and a one-command run script for `mdp-agent run`: the
executable form of "what the host must provide" in the
[harness README](../harness/README.md#agent-mode-mdp-agent), the list that
`mdp-agent check` tests at launch. The image's recipe is the one that ran
the first blind campaigns (secretary, 2026-11-06: Claude Code and Codex,
each to a packaged policy within 1 % of the exact optimum); this Dockerfile
was built and checked on 2026-11-07 (Claude Code 2.1.319, codex-cli
0.167.0, `mdp-agent check` green on a bundle with no `plugin_dir`).
Nothing here ships in the wheel or the plugin.

| file | what it is |
|---|---|
| `Dockerfile` | `python:3.12-slim`, Node 22, the Claude Code and Codex CLIs, a venv with `auto-mdp-solver[domain]` on CPU-only torch, the plugin checkout at `/opt/auto-mdp-solver/plugin`, a non-root user. No cases, no examples beyond the plugin's own three. About 1.1 GB compressed, 4.6 GB unpacked (torch and the Node toolchain are most of it). |
| `run.sh` | one unattended run: bundle mounted read-only, a fresh home, a clean environment with one credential, the run folder written to a directory you name |

## Build

```bash
cd env/
git -C .. archive v0.12.0 plugin harness | tar -x     # a release tag: harness version == plugin version
docker build -t mdp-agent:0.12.0 .
```

Staging the two folders from a tag rather than copying a checkout keeps
the image free of cases, scratch files and anything uncommitted, and makes
the harness and plugin versions equal, which the launcher's preflight
requires. Any OCI builder runs the same file; an HPC image format that
imports from Docker takes the built image as its source.

## Run

```bash
env/run.sh bundles/secretary runs/
```

The script mounts the bundle read-only at `/bundle`, the output directory
at `/run_out`, and a fresh directory as `/home/runner`, runs as your user,
and passes one credential into an otherwise empty environment:

- **Claude Code**: `CLAUDE_CODE_OAUTH_TOKEN`, a long-lived token from
  `claude setup-token`, read from a file outside any repository. It is
  honored under the fresh home with no first-run prompt (verified 2.1.319).
- **Codex, API key**: `OPENAI_API_KEY`. The launcher logs it into a fresh
  `CODEX_HOME` inside the run folder and removes it when the run ends.
- **Codex, operator home**: a writable directory holding a login's
  `auth.json`, mounted at `/codex_home`, with `brain.env.CODEX_HOME=/codex_home`
  in the bundle. Codex rewrites `auth.json` and writes sessions and state
  beside it, so the mount must stay writable for the whole walltime.

The image sets `MDP_SOLVER_PYTHON` and `MDP_AGENT_PLUGIN_DIR`, so a bundle
needs no `brain.plugin_dir`. The process runs as a non-root user, which
Claude Code requires: it refuses to bypass permissions as root, and an
unattended run needs that bypass. The container is the run's isolation —
the launcher bypasses the hosts' permission prompts, since nobody is there
to answer them — so a job runs one bundle, by one operator, with that
operator's own credential.

## Under a scheduler

A batch system wraps `run.sh` (or its one `docker run` line) in a job that
requests the cores named by the bundle's `caps.cores`, a walltime above the
bundle's `caps.walltime`, and memory for the training the run plan asks
for; the launcher's exit code is the job's. Three things to keep whatever
the system: a fresh home per run, a clean environment with the credential
passed explicitly, and the bundle mounted read-only. If the image is built
on a shared node, build on local disk — some network file systems reject
the extended attributes an image build writes.
