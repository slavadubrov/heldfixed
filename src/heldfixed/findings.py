"""Find the mistakes in tasks and runs that make a comparison wrong or weak.

An error means a result can be wrong: a task that a harness passes by doing nothing. A
warning means a result says less than it seems to: repeats that are copies of each other.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from typing import Any

from heldfixed.core import Episode, Grade, Task, grade
from heldfixed.decisions import MIN_UNITS
from heldfixed.metrics import by_harness, by_task, cluster
from heldfixed.plan import smallest_margin
from heldfixed.runner import stored_input
from heldfixed.stats import mean_interval
from heldfixed.usecase import UseCase

COPIES = 0.9  # the share of tasks with identical repeats that is reported
DRIFT = 0.1  # the relative cost change between the first and the later trials
LOST = 0.05  # the share of infrastructure errors that is still normal


@dataclass(frozen=True)
class Finding:
    rule: str
    level: str  # "error" or "warning"
    message: str
    tasks: tuple[str, ...] = ()


def lint(
    usecase: UseCase, episodes: Iterable[Episode] = (), frozen: Mapping[str, Any] | None = None
) -> list[Finding]:
    """The problems in a use case, and in its runs when you pass them. ``frozen`` is what
    run() held fixed; with it, a model that no run should have used is an error."""
    found = [*_tasks(usecase.tasks), *_splits(usecase)]
    if grades := usecase.grade(episodes):
        found += [*_results(grades), *_models(grades, frozen or {})]
        for name, gs in by_harness(grades).items():
            found += _harness(name, gs)
    return found


def _ids(tasks: Iterable[Task]) -> tuple[str, ...]:
    return tuple(t.id for t in tasks)


def _tasks(tasks: Sequence[Task]) -> Iterator[Finding]:
    if bare := [t for t in tasks if not t.checks]:
        yield Finding("no-checks", "error", "no checks, so every run passes", _ids(bare))
    # Grade a run in which the harness did nothing and said nothing.
    empty = [grade(t, Episode(t.id, reply="", actions=[])) for t in tasks if t.checks]
    if passed := [g.task for g in empty if g.passed]:
        yield Finding(
            "empty-passes",
            "error",
            "a harness that does nothing passes; add a check that needs the work, such as did()"
            " or says()",
            _ids(passed),
        )
    if unsure := [g.task for g in empty if g.unknown and not g.failed]:
        yield Finding(
            "empty-passes",
            "warning",
            "only the environment or a judge can fail a harness that does nothing; run one to"
            " see whether they do",
            _ids(unsure),
        )
    same: dict[str, list[Task]] = defaultdict(list)
    for t in tasks:
        same[json.dumps(stored_input(t), sort_keys=True)].append(t)
    copies = [ts for ts in same.values() if len(ts) > 1]
    if leaked := [t for ts in copies if len({t.split for t in ts}) > 1 for t in ts]:
        yield Finding(
            "split-leak",
            "error",
            "the same input is in more than one split, so the later split is not new",
            _ids(leaked),
        )
    loose = [t for ts in copies if len({t.cluster or t.id for t in ts}) > 1 for t in ts]
    if loose := [t for t in loose if t not in leaked]:
        yield Finding(
            "same-input",
            "warning",
            "tasks with the same input count as independent; give them one cluster",
            _ids(loose),
        )


def _splits(usecase: UseCase) -> Iterator[Finding]:
    for split in dict.fromkeys(t.split for t in usecase.tasks):
        n = usecase.independent(split)
        if n < MIN_UNITS:
            yield Finding(
                "few-tasks",
                "warning",
                f"split {split!r} has {n} independent tasks; no interval decides below {MIN_UNITS}",
            )
        elif 0 < usecase.margin < (least := smallest_margin(n)):
            yield Finding(
                "margin-unreachable",
                "warning",
                f"the margin {usecase.margin:g} is below {least:.3f}, the smallest loss that the"
                f" {n} independent tasks of split {split!r} can rule out; a cheaper harness"
                " cannot be adopted for being no worse",
            )


def _results(grades: Sequence[Grade]) -> Iterator[Finding]:
    runs = {t: gs for t, gs in by_task(grades).items() if len(gs) > 1}
    if never := [t for t, gs in runs.items() if not any(g.passed for g in gs)]:
        yield Finding(
            "never-passes",
            "warning",
            "no run of any harness passes; check that a correct run can",
            tuple(never),
        )
    always = [t for t, gs in runs.items() if all(g.passed for g in gs)]
    if always and len(by_harness(grades)) > 1:
        yield Finding(
            "always-passes",
            "warning",
            f"{len(always)} of {len(runs)} tasks pass in every run of every harness, so they"
            " cannot show a difference",
            tuple(always),
        )


def _harness(name: str, grades: list[Grade]) -> Iterator[Finding]:
    lost = [g.episode for g in grades if g.episode.infra_error]
    if len(lost) > LOST * len(grades):
        yield Finding(
            "infra-errors",
            "warning",
            f"harness {name!r} lost {len(lost)} of {len(grades)} runs to infrastructure errors,"
            f" such as {lost[0].error!r}; if the provider broke them, run them again with"
            " resume=True",
        )
    repeated = [
        [_behaviour(g.episode) for g in gs]
        for gs in by_task(grades).values()
        if len(gs) > 1 and all(_behaviour(g.episode) for g in gs)
    ]
    copies = sum(len(list(groupby(runs))) == 1 for runs in repeated)
    if copies and copies >= COPIES * len(repeated):
        yield Finding(
            "identical-repeats",
            "warning",
            f"harness {name!r} repeats itself exactly on {copies} of {len(repeated)} tasks; its"
            " extra trials add no information, unless a cache returned them",
        )
    yield from _drift(name, grades)


def _behaviour(e: Episode) -> str | None:
    """What a run did, to compare it with another; None when nothing was recorded."""
    if e.reply is None and e.actions is None:
        return None
    return json.dumps([e.reply, [[a.name, a.args] for a in e.actions or []]], sort_keys=True)


def _drift(name: str, grades: list[Grade]) -> Iterator[Finding]:
    """A first trial that costs more than the later ones, as when a prompt cache fills."""
    changes, units, later_costs = [], [], []
    for gs in by_task(grades).values():
        costs = {g.episode.trial: g.episode.cost_usd for g in gs}
        first, later = costs.pop(0, None), [c for c in costs.values() if c is not None]
        if first is not None and later:
            later_costs.append(statistics.fmean(later))
            changes.append(first - later_costs[-1])
            units.append(cluster(gs[0]))
    ci = mean_interval(changes, clusters=units)
    usual = statistics.fmean(later_costs) if later_costs else 0.0
    if ci and usual and (ci[0] > 0 or ci[1] < 0):
        share = statistics.fmean(changes) / usual
        if abs(share) >= DRIFT:
            yield Finding(
                "cost-drift",
                "warning",
                f"the first trial of harness {name!r} costs {abs(share):.0%}"
                f" {'more' if share > 0 else 'less'} than its later ones, as when a prompt cache"
                " fills; compare costs after a warm-up trial",
            )


def _models(grades: Sequence[Grade], frozen: Mapping[str, Any]) -> Iterator[Finding]:
    model = frozen.get("model")
    if not model:
        return
    allowed = [model] if isinstance(model, str) else list(model)
    other: dict[tuple[str, str], int] = defaultdict(int)
    for g in grades:
        for m in set(g.episode.models):
            if not any(_same_model(m, a) for a in allowed):
                other[g.episode.harness, m] += 1
    for (name, m), n in other.items():
        yield Finding(
            "other-model",
            "error",
            f"harness {name!r} used {m} in {n} runs; the frozen model is {', '.join(allowed)}",
        )


def _same_model(a: str, b: str) -> bool:
    """Two ids of one model. Either may have a provider before the name, and one of them a
    date after it."""
    date = r"[-@]\d{4}-?\d\d-?\d\d$"
    a, b = (name.lower().replace(":", "/") for name in (a, b))
    if not (re.search(date, a) and re.search(date, b)):
        a, b = re.sub(date, "", a), re.sub(date, "", b)
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)
