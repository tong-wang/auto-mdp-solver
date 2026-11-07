"""CLI — see the package docstring for the verbs and exit codes."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

from mdp_agent.bundle import BundleError, load_bundle
from mdp_agent.run import EXIT_BUNDLE, STATUS_OF, compose_prompt, launcher_cautions, preflight, run_bundle


def _load(path: str):
    try:
        return load_bundle(path)
    except BundleError as exc:
        print(f"bundle: {exc}", file=sys.stderr)
        return None


def cmd_check(args) -> int:
    bundle = _load(args.bundle)
    if bundle is None:
        return EXIT_BUNDLE
    from mdp_agent.brains import make_brain

    try:
        brain = make_brain(bundle)
    except BundleError as exc:
        print(f"bundle: {exc}", file=sys.stderr)
        return EXIT_BUNDLE
    skill = brain.skill_name()
    prompt = compose_prompt(bundle, skill, brain.invocation(bundle.name))
    launch = brain.launch(prompt, Path("<run-dir>"), {})
    print(f"bundle OK: {bundle.name} (variant {bundle.variant}) at {bundle.root}")
    print(f"brain: {brain.describe()}")
    print(f"caps: {bundle.caps.as_dict()}")
    python = args.python or os.environ.get("MDP_SOLVER_PYTHON") or sys.executable
    problems = preflight(bundle, brain, python)
    print(f"preflight ({python}): " + ("OK" if not problems else "; ".join(problems)))
    for c in launcher_cautions() + brain.cautions():
        print(f"caution: {c}")
    print("argv: " + " ".join(
        "<prompt>" if a == prompt else shlex.quote(a) for a in launch.argv
    ))
    if args.prompt:
        print("\n--- prompt ---\n" + prompt)
    return 0 if not problems else EXIT_BUNDLE


def cmd_run(args) -> int:
    bundle = _load(args.bundle)
    if bundle is None:
        return EXIT_BUNDLE
    try:
        code, run_dir = run_bundle(
            bundle, args.out, run_id=args.run_id, interpreter=args.python,
            backend=args.backend, skip_preflight=args.skip_preflight,
        )
    except BundleError as exc:
        print(f"bundle: {exc}", file=sys.stderr)
        return EXIT_BUNDLE
    print(f"{run_dir}: {STATUS_OF[code]} (exit {code})")
    if args.report:
        from mdp_agent.report import row_for, tsv

        text = tsv([row_for(run_dir)])
        (run_dir / "report.tsv").write_text(text)
        print(text, end="")
    return code


def cmd_report(args) -> int:
    from mdp_agent.report import row_for, tsv

    rows = [row_for(d) for d in args.run_dirs]
    print(tsv(rows), end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="mdp-agent",
        description="Run the MDP pipeline unattended from a job bundle to a packaged policy.",
    )
    sub = ap.add_subparsers(dest="verb", required=True)

    p = sub.add_parser("check", help="validate a bundle and show the launch it would make")
    p.add_argument("bundle")
    p.add_argument("--prompt", action="store_true", help="also print the composed prompt")
    p.add_argument("--python", default=None, help="interpreter to preflight (default as for run)")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("run", help="one unattended run; exit code = outcome")
    p.add_argument("bundle")
    p.add_argument("--out", default="runs", help="folder that receives the run folder (default: ./runs)")
    p.add_argument("--run-id", default=None, help="run folder name (default: {name}-{timestamp})")
    p.add_argument("--python", default=None,
                   help="interpreter for the pipeline (default: $MDP_SOLVER_PYTHON, else this one)")
    p.add_argument("--backend", default="local")
    p.add_argument("--no-report", dest="report", action="store_false",
                   help="skip writing report.tsv into the run folder")
    p.add_argument("--skip-preflight", action="store_true",
                   help="launch without the interpreter/version/binary check")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("report", help="one TSV row per run folder")
    p.add_argument("run_dirs", nargs="+")
    p.set_defaults(fn=cmd_report)

    args = ap.parse_args(argv)
    return args.fn(args)


def cli() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    raise SystemExit(main())
