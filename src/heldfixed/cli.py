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
from collections.abc import Callable
from dataclasses import asdict, replace
from importlib.metadata import version
from io import TextIOWrapper
from typing import Any

from heldfixed.core import Grade
from heldfixed.decisions import MIN_UNITS, compare, gate_failures, rank
from heldfixed.figures import failure_map_svg, frontier_svg
from heldfixed.findings import lint
from heldfixed.importers import from_harbor, from_inspect
from heldfixed.metrics import MEANS, summarize, usual_trials
from heldfixed.plan import RERUN, disagreement, smallest_difference, smallest_margin, tasks_needed
from heldfixed.report import comparison, digest, markdown_table, ranking, table, tag_table
from heldfixed.runner import load_runs, read_manifest, save_run, saved_usecase
from heldfixed.usecase import UseCase

ADOPT, FAILED, REJECT, INCONCLUSIVE = 0, 1, 10, 11
EXIT = {"adopt": ADOPT, "reject": REJECT, "inconclusive": INCONCLUSIVE}
Runs = dict[str, list[Grade]]


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return execute("heldfixed", lambda: args.command(args))


def execute(program: str, command: Callable[[], int]) -> int:
    """Run a command and return its exit code. The output is UTF-8, a mistake in the input is
    one line, and a reader that stops early is no error. heldfixed-loop uses this too."""
    if isinstance(sys.stdout, TextIOWrapper):  # a pipe on Windows has another encoding
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    try:
        code = command()
        sys.stdout.flush()
        return code
    except BrokenPipeError:  # the reader has seen enough, as `head` has after ten lines
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return FAILED
    except (OSError, ValueError) as exc:  # a bad file or mismatched runs: one line, no trace
        raise SystemExit(f"{program}: {exc}") from None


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
    c.add_argument("--objective", default="success", help="the metric to improve")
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


def load_object[T](ref: str, kind: type[T], default: str) -> T:
    """The object that ``module:NAME`` names. ``default`` is the name when there is none."""
    module, _, name = ref.partition(":")
    if not all(part.isidentifier() for part in module.split(".")):
        raise ValueError(f"{ref}: write module:NAME, such as my_tasks:{default}")
    if os.getcwd() not in sys.path:  # a module next to the runs, as a script would see it
        sys.path.insert(0, os.getcwd())
    try:
        found = getattr(importlib.import_module(module), name or default)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"{ref}: {exc}") from None
    if not isinstance(found, kind):
        raise ValueError(f"{ref} is not a {kind.__name__}")
    return found


def _load(args: argparse.Namespace) -> tuple[UseCase, Runs]:
    ref = args.usecase
    usecase = load_object(ref, UseCase, "USECASE") if ref else saved_usecase(args.runs[0])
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
    elif not found:
        print("No findings.")
    else:
        for f in found:
            tasks = f": {', '.join(f.tasks)}" if f.tasks else ""
            print(f"{f.level} {f.rule}: {f.message}{tasks}")
    return FAILED if any(f.level == "error" for f in found) else 0


def _pilot_noise(args: argparse.Namespace, runs: Runs) -> dict[str, float]:
    """What tasks_needed() must know of the noise: an option, or what the runs show."""
    rerun, between = args.rerun, args.between
    usable = [gs for all_ in runs.values() if (gs := [g for g in all_ if not g.dropped])]
    repeats = [share for gs in usable if (share := disagreement(gs)) is not None]
    if repeats and rerun is None:
        rerun = statistics.fmean(repeats)
        print(f"Two runs of one harness end differently on {rerun:.1%} of tasks.")
    if len(usable) == 2 and between is None:
        between = disagreement(*usable) or 0.0
        print(f"Runs of the two harnesses end differently on {between:.1%} of tasks.")
    return {"rerun": RERUN if rerun is None else rerun, "between": between or 0.0}


def _plan(args: argparse.Namespace) -> int:
    splits, runs = {}, {}
    if args.runs or args.usecase:
        usecase, runs = _load(args)
        splits = {t.split: usecase.independent(t.split) for t in usecase.tasks}
    noise = {**_pilot_noise(args, runs), "power": args.power}
    head = ["Trials", "Independent tasks", "Runs per harness"]
    head += [f"Shown by the {n} tasks of {split!r}" for split, n in splits.items()]
    rows = []
    for k in args.trials:
        needed = tasks_needed(args.difference, k, **noise)
        shown = (
            f"{smallest_difference(n, k, **noise):.2f}" if n >= MIN_UNITS else "too few tasks"
            for n in splits.values()
        )
        rows.append([str(k), str(needed), str(needed * k), *shown])
    print(f"To show a success difference of {args.difference:g} with the chance {args.power:g}:\n")
    print(markdown_table(head, rows))
    for split, n in splits.items():
        if n >= MIN_UNITS:
            print(f"\nThe tasks of {split!r} support a margin of {smallest_margin(n):.3f} or more.")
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


def _summaries(usecase: UseCase, runs: Runs) -> dict[str, dict[str, Any]]:
    k = usual_trials(*runs.values())
    return {name: summarize(gs, usecase.metrics, k=k) for name, gs in runs.items()}


def _summarize(args: argparse.Namespace) -> int:
    usecase, runs = _load(args)
    sums = _summaries(usecase, runs)
    missed = {name: gate_failures(s, usecase.gates) for name, s in sums.items()}
    if args.json:
        _print_json({name: {**s, "missed": missed[name]} for name, s in sums.items()})
    else:
        print(table(sums))
        if args.by_tag:
            print("\n" + tag_table(runs))
        for name, why in missed.items():
            if why:
                print(f"\n{name} misses the bar: {'; '.join(why)}")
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
        print(ranking(ranks))
    return 0


def _frontier(args: argparse.Namespace) -> int:
    print(frontier_svg(_summaries(*_load(args)), args.x, args.y, lower=args.lower), end="")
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
