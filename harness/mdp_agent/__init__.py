"""The headless front door: run the pipeline from a job spec to a packaged
policy with no human in the loop (AGENT_PLAN §16).

    mdp-agent check  <bundle>                 # validate the bundle, show the launch
    mdp-agent run    <bundle> [--out DIR]     # one unattended Phase-B run
    mdp-agent report <run-dir> [<run-dir>…]   # one TSV row per run

A **bundle** is a folder holding ``job.json`` and the domain folder
``{name}/`` with the four files Phase B starts from: the frozen IR, its
sign-off, the restatement and a *draft* run plan
(``{name}.runplan.draft.json``) that ``mdp-solve`` consumes through its
supplied-plan path. The problem statement is deliberately not part of it.

A **run** copies the domain folder into a fresh run folder, writes a launch
manifest *before* the brain starts, launches the brain (the host agent in
print mode, driving the untouched plugin skills) under the bundle's caps,
saves the raw transcript and a normalized event log beside it, and exits
with a code a scheduler can read without parsing anything:

    0  complete      package gate passes and ``{name}_policy.py`` exists
    2  bundle        the bundle does not validate
    3  stall         the brain needed a human answer (``stall.json`` says what)
    4  cap           walltime / tokens / turns / budget stopped it
    5  brain         the host program failed
    6  incomplete    the brain ended cleanly without completing

Two seams are pluggable: the **brain** (which host program runs the model —
``mdp_agent.brains``) and the **dispatch backend** (where the process runs —
``mdp_agent.backends``). Both are configuration, not code, from the
bundle's point of view.
"""

from mdp_agent.bundle import Bundle, BundleError, load_bundle
from mdp_agent.run import (
    EXIT_BRAIN, EXIT_BUNDLE, EXIT_CAP, EXIT_COMPLETE, EXIT_INCOMPLETE,
    EXIT_STALL, run_bundle,
)

__all__ = [
    "Bundle", "BundleError", "load_bundle", "run_bundle",
    "EXIT_COMPLETE", "EXIT_BUNDLE", "EXIT_STALL", "EXIT_CAP", "EXIT_BRAIN",
    "EXIT_INCOMPLETE",
]
