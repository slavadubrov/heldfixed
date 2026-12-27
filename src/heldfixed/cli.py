"""The ``heldfixed`` command. It reads runs that run() or an importer saved.

``compare`` exits with 0 for adopt, 10 for reject and 11 for inconclusive, so that a build
can act on the decision. An error exits with 1 and a wrong option with 2.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import statistics
import sys
from dataclasses import asdict, replace
from importlib.metadata import version
from typing import Any

from heldfixed.compare import MIN_UNITS, compare, gate_failures, rank
from heldfixed.core import Grade
from heldfixed.figures import failure_map_svg, frontier_svg
from heldfixed.importers import from_harbor, from_inspect
from heldfixed.lint import lint
from heldfixed.metrics import MEANS, summarize
from heldfixed.plan import RERUN, disagreement, smallest_difference, smallest_margin, tasks_needed
from heldfixed.report import comparison, digest, markdown_table, ranking, table, tag_table
from heldfixed.runner import load_runs, read_manifest, save_run, saved_usecase
from heldfixed.usecase import UseCase

ADOPT, FAILED, REJECT, INCONCLUSIVE = 0, 1, 10, 11
EXIT = {"adopt": ADOPT, "reject": REJECT, "inconclusive": INCONCLUSIVE}
Runs = dict[str, list[Grade]]


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.command(args)
    except (OSError, ValueError) as exc:  # a bad file or mismatched runs: one line, no trace
        raise SystemExit(f"heldfixed: {exc}") from None


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="heldfixed", description="Evaluate agent harnesses with the model held fixed."
    )
    p.add_argument("--version", action="version", version=f"heldfixed {version('heldfixed')}")
    commands = p.add_subparsers(required=True, metavar="COMMAND")

    def command(name: str, function: Any, text: str, runs: str = "+") -> argparse.ArgumentParser:
        c = commands.add_parser(name, help=text, description=text)
        c.set_defaults(command=function)
        c.add_argument("runs", nargs=runs, metavar="RUN", help="the folder of a saved run")
        c.add_argument("--usecase", help="module:NAME of the UseCase; imported runs need none")
        c.add_argument("--margin", type=float, help="replace the margin of the use case")
        c.add_argument("--infra", choices=("fail", "drop"), help="how infrastructure errors count")
        return c

    c = command("lint", _lint, "find mistakes in the tasks and in saved runs", "*")
    c.add_argument("--json", action="store_true", help="print JSON")

    c = command("plan", _plan, "how many tasks a success difference needs", "*")
    c.add_argument("--difference", type=float, required=True, help="the difference, such as 0.1")
    c.add_argument("--trials", type=int, nargs="+", default=[1, 3, 5, 10], help="runs per task")
    c.add_argument("--rerun", type=float, help="how often two runs of one harness disagree")
    c.add_argument("--between", type=float, help="how often runs of the two harnesses disagree")
    c.add_argument("--power", type=float, default=0.8, help="the chance to show the difference")

    c = commands.add_parser("import", help="save runs of Harbor or Inspect in this format")
    c.set_defaults(command=_import)
    c.add_argument("tool", choices=("harbor", "inspect"))
    c.add_argument("path", help="a job, a log, or a folder of them")
    c.add_argument("--out", required=True, help="the folder to save the runs in")
    c.add_argument("--harness", help="the name of the harness, when the tool's is ambiguous")
    c.add_argument("--model", help="the model to import, when there are several")
    c.add_argument("--score", help="the reward or scorer that decides, when there are several")
    c.add_argument("--passing", type=float, default=1.0, help="the lowest score that passes")

    c = command("summarize", _summarize, "a table with one row per harness")
    c.add_argument("--by-tag", action="store_true", help="add success per kind of task")
    c.add_argument("--gate", action="store_true", help="exit with 10 if a harness misses the bar")
    c.add_argument("--json", action="store_true", help="print JSON")

    c = command("compare", _compare, "decide whether a candidate replaces the base")
    c.add_argument("--base", required=True, help="the harness in use")
    c.add_argument("--candidate", required=True, help="the harness that may replace it")
    c.add_argument("--step", action="store_true", help="decide a step of a loop, not a release")
    c.add_argument("--objective", default="success", help="the metric that a step improves")
    c.add_argument("--level", type=float, default=0.95, help="the confidence level")
    c.add_argument("--json", action="store_true", help="print JSON")

    c = command("rank", _rank, "the places that the evidence allows each harness")
    c.add_argument("--metric", default="success", choices=MEANS)
    c.add_argument("--level", type=float, default=0.95, help="the confidence level")
    c.add_argument("--json", action="store_true", help="print JSON")

    c = command("frontier", _frontier, "an SVG of two metrics and the harnesses nothing beats")
    c.add_argument("--x", default="cost_per_task")
    c.add_argument("--y", default="success")
    c.add_argument("--lower", action="append", default=[], help="a custom metric: less is better")

    c = command("failures", _failures, "an SVG map of the checks each harness fails")
    c.add_argument("--by", choices=("checks", "runs"), default="checks", help="the columns")

    c = command("digest", _digest, "what each harness failed, with an example run per task")
    c.add_argument("--samples", type=int, default=1, help="failing runs to show per task")
    return p


def _usecase(ref: str) -> UseCase:
    module, _, name = ref.partition(":")
    if os.getcwd() not in sys.path:  # a use case next to the runs, as a script would see it
        sys.path.insert(0, os.getcwd())
    try:
        found = getattr(importlib.import_module(module), name or "USECASE")
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"--usecase {ref}: {exc}") from None
    if not isinstance(found, UseCase):
        raise ValueError(f"--usecase {ref} is not a UseCase")
    return found


def _load(args: argparse.Namespace) -> tuple[UseCase, Runs]:
    usecase = _usecase(args.usecase) if args.usecase else saved_usecase(args.runs[0])
    if args.margin is not None:
        usecase = replace(usecase, margin=args.margin)
    if args.infra:
        usecase = replace(usecase, infra=args.infra)
    return usecase, load_runs(usecase, *args.runs) if args.runs else {}


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, default=str))


def _lint(args: argparse.Namespace) -> int:
    if not args.runs and not args.usecase:
        raise ValueError("lint needs --usecase, a saved run, or both")
    usecase, runs = _load(args)
    frozen = read_manifest(args.runs[0])["frozen"] if args.runs else None
    found = lint(usecase, [g.episode for gs in runs.values() for g in gs], frozen)
    if args.json:
        _print_json([asdict(f) for f in found])
    for f in found if not args.json else ():
        print(f"{f.level} {f.rule}: {f.message}" + (f": {', '.join(f.tasks)}" if f.tasks else ""))
    if not found and not args.json:
        print("No findings.")
    return FAILED if any(f.level == "error" for f in found) else 0


def _plan(args: argparse.Namespace) -> int:
    rerun, between, splits = args.rerun, args.between, {}
    if args.runs or args.usecase:
        usecase, runs = _load(args)
        splits = {t.split: usecase.independent(t.split) for t in usecase.tasks}
        usable = [[g for g in gs if not g.dropped] for gs in runs.values()]
        if usable and rerun is None:
            rerun = statistics.fmean(disagreement(gs) for gs in usable)
            print(f"Two runs of one harness end differently on {rerun:.1%} of tasks.")
        if len(usable) == 2 and between is None:
            between = disagreement(*usable)
            print(f"Runs of the two harnesses end differently on {between:.1%} of tasks.")
    noise = {"rerun": RERUN if rerun is None else rerun, "between": between, "power": args.power}
    needed = {k: tasks_needed(args.difference, k, **noise) for k in args.trials}
    print(f"A difference of {args.difference:g} is shown with the chance {args.power:g} by:\n")
    print(
        markdown_table(
            ["Trials", "Independent tasks", "Runs per harness"],
            [[str(k), str(n), str(n * k)] for k, n in needed.items()],
        )
    )
    for split, n in splits.items():
        if n < MIN_UNITS:
            print(f"\nSplit {split!r} has {n} independent tasks, too few for any interval.")
            continue
        shown = [f"{smallest_difference(n, k, **noise):.2f} with {k}" for k in args.trials]
        print(
            f"\nThe {n} independent tasks of split {split!r} show a difference of"
            f" {', '.join(shown)} trials. They cannot support a margin below"
            f" {smallest_margin(n):.3f}."
        )
    return 0


def _import(args: argparse.Namespace) -> int:
    read = {"harbor": from_harbor, "inspect": from_inspect}[args.tool]
    usecase, episodes, frozen = read(
        args.path,
        harness=args.harness,
        model=args.model,
        score=args.score,
        passing=args.passing,
    )
    save_run(usecase, episodes, frozen, args.out)
    names = ", ".join(dict.fromkeys(e.harness for e in episodes))
    print(
        f"Saved {len(episodes)} runs of {len(usecase.tasks)} tasks in {args.out}: harness"
        f" {names}, model {frozen['model']}."
    )
    return 0


def _summarize(args: argparse.Namespace) -> int:
    usecase, runs = _load(args)
    sums = {name: summarize(gs, usecase.metrics) for name, gs in runs.items()}
    missed = {name: gate_failures(s, usecase.gates) for name, s in sums.items()}
    if args.json:
        _print_json({name: {**s, "missed": missed[name]} for name, s in sums.items()})
    else:
        print(table(sums))
        if args.by_tag:
            print("\n" + tag_table(runs))
        lines = [f"{name} misses the bar: {'; '.join(why)}" for name, why in missed.items() if why]
        print("\n" + "\n".join(lines) if lines else "", end="\n" if lines else "")
    return REJECT if args.gate and any(missed.values()) else 0


def _compare(args: argparse.Namespace) -> int:
    usecase, runs = _load(args)
    if absent := {args.base, args.candidate} - runs.keys():
        raise ValueError(f"no harness {', '.join(sorted(absent))}; the runs have {', '.join(runs)}")
    c = compare(
        usecase,
        runs[args.base],
        runs[args.candidate],
        step=args.step,
        objective=args.objective,
        level=args.level,
    )
    if args.json:
        _print_json(asdict(c))
    else:
        print(comparison(c))
    return EXIT[c.decision]


def _rank(args: argparse.Namespace) -> int:
    usecase, runs = _load(args)
    ranks = rank(usecase, runs, metric=args.metric, level=args.level)
    if args.json:
        _print_json([asdict(r) for r in ranks])
    else:
        print(ranking(ranks, args.metric))
    return 0


def _frontier(args: argparse.Namespace) -> int:
    usecase, runs = _load(args)
    sums = {name: summarize(gs, usecase.metrics) for name, gs in runs.items()}
    print(frontier_svg(sums, args.x, args.y, lower=args.lower), end="")
    return 0


def _failures(args: argparse.Namespace) -> int:
    print(failure_map_svg(_load(args)[1], by=args.by), end="")
    return 0


def _digest(args: argparse.Namespace) -> int:
    runs = _load(args)[1]
    print("\n".join(digest(gs, samples=args.samples) for gs in runs.values()), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
