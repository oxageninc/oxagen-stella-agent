"""Command line entry point: `oxagen-stella-agent run` and `oxagen-stella-agent hook`."""

import argparse
import os
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version


def _package_version() -> str:
    try:
        return version("oxagen-stella-agent")
    except PackageNotFoundError:
        return "unknown"


def _spend_limit(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number") from None
    if number <= 0:
        raise argparse.ArgumentTypeError("the spend limit must be greater than 0")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oxagen-stella-agent",
        description="Run the Stella coding agent under Oxagen.",
    )
    parser.add_argument("--version", action="version", version=_package_version())
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    run = commands.add_parser(
        "run",
        help="run the task on stdin in Stella, with Oxagen checking and recording each step",
        description=(
            "Read a task from stdin, run it in Stella, and write the final text to stdout. "
            "Oxagen sets OXAGEN_AGENT, OXAGEN_SESSION_ID, and OXAGEN_HOOK "
            "when it starts this command."
        ),
    )
    run.add_argument("--cwd", metavar="DIR", help="directory to run Stella in (default: current)")
    run.add_argument("--model", metavar="PROVIDER/ID", help="model for this run")
    run.add_argument(
        "--spend-limit", metavar="USD", type=_spend_limit, help="stop the run past this spend"
    )
    run.add_argument(
        "--stella",
        metavar="PATH",
        help="the Stella binary (default: $STELLA_BIN, then stella on PATH)",
    )
    run.add_argument(
        "-v", "--verbose", action="store_true", help="log lines and events the runner ignores"
    )

    commands.add_parser(
        "hook",
        help="Stella hook shim: read one event on stdin, ask Oxagen, print Stella's decision",
        description="Run by Stella once per hook event. Reads OXAGEN_HOOK and OXAGEN_SESSION_ID.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "hook":
        from oxagen_stella_agent.hook import main as hook_main

        return hook_main()

    from oxagen_stella_agent.run import EXIT_USAGE, RunOptions, run_agent

    if sys.stdin.isatty():
        sys.stderr.write("oxagen-stella-agent: pipe the task to run on stdin.\n")
        return EXIT_USAGE
    try:
        prompt = sys.stdin.buffer.read().decode("utf-8")
    except UnicodeDecodeError:
        sys.stderr.write("oxagen-stella-agent: the prompt on stdin is not valid UTF-8.\n")
        return EXIT_USAGE
    options = RunOptions(
        cwd=args.cwd,
        model=args.model,
        spend_limit=args.spend_limit,
        stella=args.stella,
        verbose=args.verbose,
    )
    return run_agent(options, prompt, os.environ, sys.stdout, sys.stderr)
