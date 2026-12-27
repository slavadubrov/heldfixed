"""A use case: the tasks a harness is built for and the bar it must clear."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import KW_ONLY, dataclass, field
from math import isfinite

from heldfixed.core import Check, Episode, Grade, Task, grade
from heldfixed.metrics import COUNTS, MEANS, POOLED, Metric, check_names

Bound = tuple[str, float]  # ("<=", 0.5) or (">=", 0.8)


@dataclass
class UseCase:
    """The tasks and the rules of one evaluation. Fix them before the runs.

    ``gates`` are absolute bars on a harness, such as ``{"violations": ("<=", 0)}``.
    ``metrics`` adds use-case metrics to the required ones. ``margin`` is how much success
    a cheaper harness may lose and still be adopted. ``guardrails`` bound how much other
    metrics may get worse, as limits on candidate minus base: ``{"latency_p95": ("<=",
    2.0)}`` lets p95 latency rise by at most 2 seconds. ``infra`` says what a run that the
    provider or the runner broke counts as: "fail" counts it as failed, "drop" leaves it out
    of every rate and reports how many were dropped."""

    name: str
    tasks: list[Task]
    _: KW_ONLY
    gates: Mapping[str, Bound] = field(default_factory=dict)
    metrics: Mapping[str, Metric] = field(default_factory=dict)
    margin: float = 0.0
    version: str = "1"
    guardrails: Mapping[str, Bound] = field(default_factory=dict)
    infra: str = "fail"

    def __post_init__(self) -> None:
        if again := [t for t, n in Counter(t.id for t in self.tasks).items() if n > 1]:
            raise ValueError(f"duplicate task ids: {', '.join(again)}")
        for t in self.tasks:
            for c in t.checks:
                if not isinstance(c, Check):
                    raise ValueError(
                        f"task {t.id!r}: wrap {c!r} in Check(name, fn) to use it as a check"
                    )
        self.validate()

    def validate(self) -> None:
        """Raise ValueError when a rule cannot be applied. compare() calls it again, because
        the rules may have changed since the use case was made."""
        check_names(self.metrics)
        measured = {*MEANS, *POOLED, *self.metrics}
        for kind, bounds, known in (
            ("gate", self.gates, measured.union(COUNTS)),
            ("guardrail", self.guardrails, measured),
        ):
            for metric, bound in bounds.items():
                if metric not in known:
                    raise ValueError(f"{kind} on {metric!r}: use one of {sorted(known)}")
                if not _is_bound(bound):
                    raise ValueError(f"{kind} on {metric!r} needs ('>=' or '<=', a finite limit)")
        if not isfinite(self.margin) or self.margin < 0:
            raise ValueError("margin must be finite and nonnegative")
        if self.infra not in ("fail", "drop"):
            raise ValueError("infra must be 'fail' or 'drop'")

    def split(self, name: str) -> list[Task]:
        return [t for t in self.tasks if t.split == name]

    def independent(self, split: str) -> int:
        """The independent tasks of a split: tasks that share a cluster count once."""
        return len({t.cluster or ("task", t.id) for t in self.split(split)})

    def grade(self, episodes: Iterable[Episode]) -> list[Grade]:
        """Grade episodes against this use case. An unknown task id is an error, not a
        skip: an episode that cannot be graded must not disappear from the totals."""
        by_id = {t.id: t for t in self.tasks}
        out = []
        for e in episodes:
            if e.task_id not in by_id:
                raise ValueError(f"use case {self.name!r} has no task {e.task_id!r}")
            g = grade(by_id[e.task_id], e)
            g.dropped = e.infra_error and self.infra == "drop"
            out.append(g)
        return out


def _is_bound(bound: object) -> bool:
    if not isinstance(bound, tuple) or len(bound) != 2 or bound[0] not in (">=", "<="):
        return False
    return isinstance(bound[1], int | float) and isfinite(bound[1])
