# `env/` — a reference host for agent mode

The container and job scripts that ran the first blind campaigns of
`mdp-agent run` (secretary, 2026-11-06: Claude Code and Codex, each to a
packaged policy within 1 % of the exact optimum). They are the executable
form of "what the host must provide" in the
[harness README](../harness/README.md#agent-mode-mdp-agent); `mdp-agent
check` tests the same list at launch. Nothing here ships in the wheel or
the plugin.

| file | what it is |
|---|---|
| `mdp_agent.def` | Apptainer definition: `python:3.12-slim`, Node 22, Claude Code CLI, Codex CLI, a venv with `auto-mdp-solver[domain]` on CPU-only torch, the plugin checkout at `/opt/auto-mdp-solver/plugin`. No cases, no examples beyond the plugin's own three. About 1 GB. |
| `build_job.pbs` | builds the image on a compute node, on node-local temp |
| `run_job.pbs` | one unattended run per job: bundle mounted read-only, a fresh home, a clean environment with the one credential passed explicitly, the run folder written to shared storage |

## Build

```bash
cd env/
git -C .. archive v0.12.0 plugin harness | tar -x     # a release tag: harness version == plugin version
apptainer build --fakeroot mdp_agent.sif mdp_agent.def
```

On a cluster, submit `build_job.pbs` instead after editing its site lines.
Two site facts the scripts encode: a build on a network tmpdir fails on
extended attributes, so the build uses `/tmp` on the node; and a site that
binds paths into every container (the build sandbox included) needs those
mount points created in `%setup`.

## Run

```bash
qsub -N secretary -v BUNDLE=secretary run_job.pbs
```

The job binds the bundle read-only at `/bundle`, a per-run folder at
`/run_out`, and a fresh directory as `/home/runner` — Apptainer sets `HOME`
through `--home`, not `--env`. `--contain --cleanenv` keeps the node's
environment out; the credential is the one variable passed in:

- **Claude Code**: `CLAUDE_CODE_OAUTH_TOKEN`, a long-lived token from
  `claude setup-token`, kept in a file outside the repository. Honored under
  the fresh home (verified 2.1.319).
- **Codex, API key**: `OPENAI_API_KEY`. The launcher logs it into a fresh
  `CODEX_HOME` inside the run folder and removes it when the run ends.
- **Codex, operator home**: a writable directory holding a login's
  `auth.json`, bound at `/codex_home`, with `brain.env.CODEX_HOME=/codex_home`
  in the bundle. Codex rewrites `auth.json` and writes sessions and state
  beside it, so the bind must be writable for the whole walltime.

The image sets `MDP_SOLVER_PYTHON` and `MDP_AGENT_PLUGIN_DIR`, so a bundle
needs no `brain.plugin_dir`. Inside the container the process runs as the
submitting user, which is what Claude Code requires: it refuses to bypass
permissions as root. The container is the run's isolation — the launcher
bypasses the hosts' permission prompts, since nobody is there to answer
them — so the job runs one bundle, by one operator, with that operator's
own credential.

## Adapting

Another scheduler changes the `#PBS` lines and nothing else: the
`apptainer exec` line is the whole contract. Docker follows the same steps
(`FROM python:3.12-slim`, the `%post` commands, the two environment
variables), with the one addition that the container must run as a
non-root user.
