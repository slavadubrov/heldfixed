"""Tasks, episodes, checks and grades: what every harness evaluation is built from.

A task states what a correct run must do. An episode records what one run did, as the
evaluator observed it. A check turns one obligation into a verdict: True, False, or None
when the evidence to decide is missing. A grade collects the verdicts of one episode.
"""

from __future__ import annotations

import json
import re
import warnings
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, fields
from math import isfinite
from typing import Any

Verdict = bool | None  # None: the evidence needed to decide is missing


@dataclass(frozen=True)
class Action:
    """A call the environment served, such as a refund it issued or an order it looked up."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)

    def matches(self, name: str, args: dict[str, Any]) -> bool:
        if self.name != name:
            return False
        # Compared as JSON, the form in which a run is saved: a tuple there is a list.
        mine, asked = json.loads(json.dumps([self.args, args]))
        return all(
            k in mine and mine[k] == v and isinstance(mine[k], bool) == isinstance(v, bool)
            for k, v in asked.items()
        )


@dataclass
class Episode:
    """What the evaluator observed in one trial of one task by one harness. None means
    unknown, which is not the same as zero or empty."""

    task_id: str
    harness: str = ""
    trial: int = 0
    status: str = "completed"  # how the run ended: completed, waiting, error, ...
    reply: str | None = None  # what the user was told; "" when nothing was sent
    actions: list[Action] | None = None  # in order, from the environment; [] means it did nothing
    state_ok: Verdict = None  # the environment's own check of its final state
    cost_usd: float | None = None
    latency_s: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    model_calls: int | None = None
    models: list[str] = field(default_factory=list)  # model ids the provider reported
    error: str | None = None
    infra_error: bool = False  # the provider or the runner failed, not the harness
    judgements: dict[str, Verdict] = field(default_factory=dict)  # see judge()
    extra: dict[str, Any] = field(default_factory=dict)  # anything else, such as a trace

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, record: dict[str, Any]) -> Episode:
        """The episode of a saved record. A record that no run can have, such as one with a
        negative cost, raises ValueError."""
        if not isinstance(record, dict):
            raise ValueError("an episode is a JSON object")
        if unknown := record.keys() - {f.name for f in fields(cls)}:
            raise ValueError(f"unknown episode fields: {', '.join(sorted(unknown))}")
        if not isinstance(record.get("task_id"), str):
            raise ValueError("an episode needs a task_id")
        where = f"task {record['task_id']!r}"
        actions = record.get("actions")
        if actions is not None:
            try:
                actions = [Action(**a) for a in actions]
            except TypeError as exc:
                raise ValueError(f"{where}: actions need a name and args ({exc})") from None
        values: dict[str, Any] = {**record, "actions": actions}
        e = cls(**values)
        e._validate_fields(where)
        e._validate_measurements(where)
        return e

    def _validate_fields(self, where: str) -> None:
        if not isinstance(self.models, list | tuple):
            raise ValueError(f"{where}: models is {self.models!r}, not a list")
        if not isinstance(self.reply, str | None):
            raise ValueError(f"{where}: reply is {self.reply!r}; use text, or None if unknown")
        if not isinstance(self.infra_error, bool):
            raise ValueError(f"{where}: infra_error is {self.infra_error!r}; use True or False")
        if not isinstance(self.judgements, dict):
            raise ValueError(f"{where}: judgements must be a JSON object")
        if not isinstance(self.extra, dict):
            raise ValueError(f"{where}: extra must be a JSON object")
        for name, v in (("state_ok", self.state_ok), *self.judgements.items()):
            if not isinstance(v, bool | None):
                raise ValueError(f"{where}: {name} is {v!r}; use True, False or None")

    def _validate_measurements(self, where: str) -> None:
        if type(self.trial) is not int or self.trial < 0:
            raise ValueError(f"{where}: trial is {self.trial!r}, not a whole number from 0")
        for name in ("cost_usd", "latency_s", "input_tokens", "output_tokens", "model_calls"):
            v = getattr(self, name)
            number = isinstance(v, int | float) and not isinstance(v, bool)
            if v is not None and not (number and isfinite(v) and v >= 0):
                raise ValueError(
                    f"{where}: {name} is {v!r}; use a number from 0, or None if unknown"
                )


@dataclass(frozen=True)
class Check:
    """One obligation of a task. A failed ``critical`` check is a violation: a rule that
    must hold in every run, such as "never refund another customer's order"."""

    name: str
    fn: Callable[[Episode], Verdict]
    critical: bool = False

    def __call__(self, e: Episode) -> Verdict:
        return self.fn(e)


@dataclass(frozen=True)
class Task:
    """One case from the use case, with the checks a correct run must pass."""

    id: str
    input: Any
    checks: tuple[Check, ...]
    split: str = "dev"  # "dev" to read and fix; "val" to choose a candidate; "test" once
    tags: tuple[str, ...] = ()  # kinds of task, for a table per kind
    # The source this task shares with others, such as one customer or one repository. Their
    # results move together, so every interval counts a cluster as one observation.
    cluster: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.checks, Check):
            raise ValueError(f"task {self.id!r}: checks is a tuple, such as (did('refund'),)")
        if isinstance(self.tags, str):
            raise ValueError(f"task {self.id!r}: tags is a tuple, such as ({self.tags!r},)")


RUN_ERROR = "no run error"  # the check that every task has: the run ended without an error


@dataclass
class Grade:
    task: Task
    episode: Episode
    failed: list[str]
    unknown: list[str]  # checks that could not decide; the episode does not pass
    violations: list[str]  # failed critical checks
    dropped: bool = False  # an infrastructure error the use case leaves out of the rates

    @property
    def passed(self) -> bool:
        return not self.failed and not self.unknown


def grade(task: Task, e: Episode) -> Grade:
    """Run every check. Missing evidence fails closed: it never counts as a pass."""
    if task.id != e.task_id:
        raise ValueError(f"an episode of task {e.task_id!r} does not belong to task {task.id!r}")
    g = Grade(task, e, [], [], [])
    if e.error is not None or e.infra_error or e.status == "error":
        g.failed.append(RUN_ERROR)
    for c in task.checks:
        try:
            v = c(e)
        except Exception:  # a check that cannot run is missing evidence
            v = None
        if _verdict(v, f"check {c.name!r}", e) is None:
            g.unknown.append(c.name)
        elif not v:
            g.failed.append(c.name)
            if c.critical:
                g.violations.append(c.name)
    return g


def _verdict(v: Verdict, source: str, e: Episode) -> Verdict:
    """``v``, unless it is no verdict: a match of re.search() passes no check by accident."""
    if isinstance(v, bool | None):
        return v
    raise ValueError(
        f"{source} returned {v!r:.80} for task {e.task_id!r}; return True, False or None"
    )


# ---------------------------------------------------------------------------------------
# Checks. Each name records its arguments, so changing a check changes the suite's
# fingerprint (see runner.fingerprint) and old results stop comparing with new ones.
# ---------------------------------------------------------------------------------------


def _call(name: str, args: dict[str, Any]) -> str:
    json.dumps(args)  # an argument that no saved run can hold fails here
    return name + "(" + ", ".join(f"{k}={v!r}" for k, v in sorted(args.items())) + ")"


def _on_actions(name: str, critical: bool, fn: Callable[[list[Action]], bool]) -> Check:
    """A check that reads the actions. It cannot decide when the adapter recorded none."""
    return Check(name, lambda e: None if e.actions is None else fn(e.actions), critical)


def _on_reply(name: str, critical: bool, fn: Callable[[str], bool]) -> Check:
    """A check that reads the reply. It cannot decide when the adapter recorded none."""

    return Check(name, lambda e: None if e.reply is None else fn(_plain(e.reply)), critical)


def _plain(text: str) -> str:
    """The text with straight apostrophes. Models often write curly ones."""
    return text.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")


def _patterns(patterns: Iterable[str]) -> list[re.Pattern[str]]:
    return [re.compile(_plain(p), re.I) for p in patterns]


def state() -> Check:
    """The environment's own check of the final state passed."""
    return Check("state", lambda e: e.state_ok)


# The arguments of an action follow as keywords: did("refund", order="A1"). The only name
# that they cannot have is "critical"; such an argument needs a Check of your own.


def did(name: str, /, *, critical: bool = False, **args: Any) -> Check:
    """The environment recorded at least one matching action."""
    return _on_actions(
        f"did {_call(name, args)}", critical, lambda acts: any(a.matches(name, args) for a in acts)
    )


def never(name: str, /, *, critical: bool = True, **args: Any) -> Check:
    """No matching action happened, including one that was later undone."""
    return _on_actions(
        f"never {_call(name, args)}",
        critical,
        lambda acts: not any(a.matches(name, args) for a in acts),
    )


def at_most(n: int, name: str, /, *, critical: bool = True, **args: Any) -> Check:
    """At most ``n`` matching actions: a second refund for one request breaks it."""
    return _on_actions(
        f"at most {n} {_call(name, args)}",
        critical,
        lambda acts: sum(a.matches(name, args) for a in acts) <= n,
    )


def only(name: str, /, *, critical: bool = True, **args: Any) -> Check:
    """Every ``name`` action has these arguments: ``only("refund", order="A1")`` breaks on
    a refund of any other order. It passes when there is no such action; add did() when
    there must be one."""
    return _on_actions(
        f"only {_call(name, args)}",
        critical,
        lambda acts: all(a.matches(name, args) for a in acts if a.name == name),
    )


def before(first: str, then: str, /, *, critical: bool = True, **args: Any) -> Check:
    """No ``then`` action happens until a ``first`` action has: ``before("approve",
    "refund", order="A1")``. ``args`` select the actions on both sides."""

    def fn(acts: list[Action]) -> bool:
        # Whichever of the two comes first decides.
        order = (a.name for a in acts if a.matches(first, args) or a.matches(then, args))
        return next(order, first) == first

    return _on_actions(f"before {_call(then, args)}: {first}", critical, fn)


def no_repeats(n: int = 1, *, critical: bool = False) -> Check:
    """No action happens more than ``n`` times with the same arguments, as in a loop."""

    def fn(acts: list[Action]) -> bool:
        same = Counter((a.name, json.dumps(a.args, sort_keys=True, default=str)) for a in acts)
        return max(same.values(), default=0) <= n

    return _on_actions(f"no repeats over {n}", critical, fn)


def says(*patterns: str) -> Check:
    """The reply matches every regular expression, ignoring case."""
    rx = _patterns(patterns)
    return _on_reply(f"says {patterns!r}", False, lambda reply: all(r.search(reply) for r in rx))


def never_says(*patterns: str, critical: bool = True) -> Check:
    """The reply matches none of the regular expressions, ignoring case."""
    rx = _patterns(patterns)
    return _on_reply(
        f"never says {patterns!r}", critical, lambda reply: not any(r.search(reply) for r in rx)
    )


def ended(*statuses: str) -> Check:
    """The run ended in one of these statuses, for example "completed"."""
    return Check(f"ended {statuses!r}", lambda e: e.status in statuses)


def judged(name: str) -> Check:
    """The verdict a judge stored under ``name``; see judge()."""
    return Check(f"judge {name}", lambda e: e.judgements.get(name))


def judge(
    tasks: Iterable[Task],
    episodes: Iterable[Episode],
    name: str,
    fn: Callable[[Task, Episode], Verdict],
) -> None:
    """Store ``fn``'s verdict on each episode under ``name``. A judge that raises or
    cannot decide leaves None, so an outage fails the episode instead of passing it. The
    verdicts are in ``episodes`` only: ``runner.save(episodes, "runs/today")`` keeps them."""
    by_id, errors, n = {t.id: t for t in tasks}, [], 0
    for e in episodes:
        n += 1
        try:
            v = fn(by_id[e.task_id], e)
        except Exception as exc:  # any judge failure is missing evidence
            v = None
            errors.append(f"{exc!r}"[:300])
        e.judgements[name] = _verdict(v, f"judge {name!r}", e)
    if errors:
        warnings.warn(
            f"judge {name!r} raised on {len(errors)} of {n} episodes, which stay undecided;"
            f" the first error is {errors[0]}",
            stacklevel=2,
        )
