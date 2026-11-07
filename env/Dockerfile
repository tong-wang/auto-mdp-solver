# Reference host for `mdp-agent run`.
#
# One image holding the harness (with the domain extra, CPU-only torch), the
# plugin checkout, and both host CLIs — and nothing of any case. Stage the
# two folders beside this file from a release tag, then build:
#
#   git archive v0.12.0 plugin harness | tar -x
#   docker build -t mdp-agent:0.12.0 .
#
# Staging from a tag makes the harness version equal the plugin version,
# which `mdp-agent check` requires. The same steps build under any OCI
# tool; a rootless or HPC runtime that cannot honor USER runs the process
# as the invoking user, which serves the same purpose.

FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl git ca-certificates build-essential procps \
 && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
 && apt-get install -y --no-install-recommends nodejs \
 && npm install -g @anthropic-ai/claude-code @openai/codex \
 && rm -rf /var/lib/apt/lists/* /root/.npm /root/.cache

COPY plugin  /opt/auto-mdp-solver/plugin
COPY harness /opt/auto-mdp-solver/harness

# the CPU wheel keeps the image near 1 GB; scipy because several cases declare it
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
 && /opt/venv/bin/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && /opt/venv/bin/pip install --no-cache-dir "/opt/auto-mdp-solver/harness[domain]" "scipy>=1.11,<2" \
 && chmod -R a+rX /opt/auto-mdp-solver /opt/venv

ENV MDP_SOLVER_PYTHON=/opt/venv/bin/python \
    MDP_AGENT_PLUGIN_DIR=/opt/auto-mdp-solver/plugin \
    PATH=/opt/venv/bin:/usr/local/bin:$PATH

# an unattended run bypasses the host's permission prompts, and Claude Code
# refuses that as root
RUN useradd --create-home --uid 1000 runner
USER runner
WORKDIR /home/runner
ENTRYPOINT []
CMD ["mdp-agent", "--help"]
