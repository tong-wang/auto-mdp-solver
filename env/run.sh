#!/usr/bin/env bash
# One unattended run in the reference image.
#
#   env/run.sh <bundle dir> <out dir> [image]
#
# The bundle is mounted read-only, the run folder lands in <out dir>, the
# container gets a fresh home for this run only, a clean environment, and
# exactly one credential — the three things that keep a run reproducible
# and the operator's key out of the run's artifacts. Any scheduler wraps
# this one command; nothing else is needed on the node.
set -euo pipefail
BUNDLE=$(realpath "$1")
OUT=$(realpath -m "$2")
IMAGE=${3:-mdp-agent:0.12.0}
HOME_DIR=$(mktemp -d "${OUT%/}/.home.XXXXXX")   # fresh per run; remove it afterwards if you like
mkdir -p "$OUT"
CORES=${CORES:-4}

# --- credential: one block, matching the bundle's brain.host ---
# Claude Code: a long-lived token from `claude setup-token`, kept in a file
# outside any repository and passed through the environment
CRED=(-e CLAUDE_CODE_OAUTH_TOKEN="$(cat "${CLAUDE_TOKEN_FILE:-$HOME/.config/mdp-agent/claude_token}")")
# Codex, API key: the launcher logs it into a fresh CODEX_HOME inside the run folder
# CRED=(-e OPENAI_API_KEY="$(cat "${OPENAI_KEY_FILE:-$HOME/.config/mdp-agent/openai_key}")")
# Codex, operator home (a ChatGPT login): a writable directory holding that
# login's auth.json, with brain.env CODEX_HOME=/codex_home in the bundle
# CRED=(-v "$HOME/.config/mdp-agent/codex_home":/codex_home)

docker run --rm \
  --user "$(id -u):$(id -g)" --cpus "$CORES" \
  -v "$BUNDLE":/bundle:ro -v "$OUT":/run_out -v "$HOME_DIR":/home/runner \
  -e HOME=/home/runner -e OMP_NUM_THREADS="$CORES" -e MKL_NUM_THREADS="$CORES" \
  "${CRED[@]}" \
  "$IMAGE" mdp-agent run /bundle --out /run_out
RC=$?
cat "$OUT"/*/report.tsv 2>/dev/null || true
exit $RC
