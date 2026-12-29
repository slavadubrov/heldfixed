"""Compare harnesses on the same tasks and decide: adopt, reject or inconclusive.

docs/decisions.md explains the rules and shows how often they are wrong on simulated runs.
"""

from __future__ import annotations

import operator
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations
from math import isclose
from typing import Any

from heldfixed.core import Grade
from heldfixed.metrics import (
    COSTS,
    COUNTS,
    LOWER_IS_BETTER,
    MEANS,
    PER_RUN,
    POOLED,
    Metric,
    by_cluster,
    by_task,
    cluster,
    decimals,
    mean_metric,
    measured,
    summarize,
    task_values,
    unmeasured,
    usual_trials,
    value,
)
from heldfixed.stats import (
    ZERO,
    Interval,
    bootstrap,
    check_level,
    holm,
    mean_interval,
    mean_test,
    permutation_test,
    sign_flip_test,
)
from heldfixed.usecase import UseCase

Delta = tuple[float, Interval]  # candidate minus base, and its interval
Outcome = tuple[str, list[str]]  # adopt, reject or inconclusive, and the reasons
OPS = {">=": operator.ge, "<=": operator.le}
# Compared in every comparison, beside success and the use case's metrics and guardrails.
COMPARED = ("cost_per_task", "latency_p50", "latency_p95", "calls_per_task", "tokens_per_task")
# With five units that all improve, a sign-flip test cannot go below p = 0.06; six reach 0.03.
MIN_UNITS = 6


@dataclass
class Comparison:
    base: str
    candidate: str
    tasks: int  # tasks with a usable run of both harnesses
    # Candidate minus base for every compared metric, with a paired interval; None when the
    # metric is unknown for either harness. Success is always known.
    deltas: dict[str, Delta | None]
    better: list[str]  # tasks the candidate passed more often
    worse: list[str]
    summaries: dict[str, dict[str, Any]]
    level: float = 0.95  # the confidence level of every interval in deltas
    left_out: list[str] = field(default_factory=list)  # tasks that lost every run of one side
    decision: str = ""  # adopt, reject or inconclusive
    reasons: list[str] = field(default_factory=list)

    @property
    def diff(self) -> float:
        """Candidate success minus base success, averaged over the shared tasks."""
        return self._success[0]

    @property
    def ci(self) -> Interval:
        return self._success[1]

    @property
    def _success(self) -> Delta:
        success = self.deltas["success"]
        assert success is not None
        return success


def gate_failures(summary: Mapping[str, Any], gates: Mapping[str, tuple[str, float]]) -> list[str]:
    """The absolute bars a harness misses. A metric that cannot be computed misses its
    bar, and so does a cost bar while any run's cost is unknown."""
    return list(_missed(summary, gates).values())


def _missed(summary: Mapping[str, Any], gates: Mapping[str, tuple[str, float]]) -> dict[str, str]:
    """Each missed bar's metric, with the reason."""
    out = {}
    for metric, (op, limit) in gates.items():
        v, unpriced = measured(summary, metric), summary.get("unknown_cost")
        if v is None:
            why = f"cost unknown for {_count(unpriced, 'run')}" if unpriced else "not measured"
            out[metric] = f"{metric}: {why if metric in COSTS else 'not measured'}"
        elif not _holds(v, op, limit):
            out[metric] = f"{metric} = {v:.4g}, needs {op} {limit:g}"
    return out


def _holds(value: float, op: str, limit: float) -> bool:
    """Whether a value meets a limit. A miss that is only roundoff meets it."""
    return OPS[op](value, limit) or isclose(value, limit, abs_tol=ZERO)


def _significant(p: float, level: float) -> bool:
    return p <= 1 - level + ZERO


def compare(
    usecase: UseCase,
    base: Sequence[Grade],
    candidate: Sequence[Grade],
    *,
    step: bool = False,
    objective: str = "success",
    level: float = 0.95,
    seed: int = 0,
) -> Comparison:
    """Pair two harnesses task by task and decide whether the candidate replaces the base.
    Both ran the same tasks, so the difference per task leaves out how hard the task is.

    A release (the default) asks whether the candidate may serve users: it must clear every
    gate, and be more successful or cheaper and no worse than the margin. ``step=True`` asks
    whether the candidate is a better base for the next change of an improvement loop: a bar
    that the base misses too does not reject it, and repeated runs of these tasks decide,
    not a claim about new ones. ``objective`` names a metric to lower while success holds,
    such as ``latency_p95``. A release then looks at it in place of the cost.

    ``level`` is the confidence level. After comparing K candidates with one base, ``1 -
    0.05 / K`` shows which decisions still hold."""
    check_level(level)
    usecase.validate()
    check_sides(base, candidate)
    if objective not in ("success", *COMPARED):
        raise ValueError(f"objective {objective!r}: use success or one of {', '.join(COMPARED)}")
    names = (base[0].episode.harness or "base", candidate[0].episode.harness or "candidate")
    if names[0] == names[1]:  # two versions of one harness
        names = (f"{names[0]} (base)", f"{names[1]} (candidate)")
    pairs = _Pairs(base, candidate)
    gated = [m for m in usecase.gates if m not in COUNTS]
    compared = ["success", *COMPARED, *usecase.metrics, *usecase.guardrails, *gated]
    summaries = {
        name: summarize(gs, usecase.metrics, k=pairs.k, seed=seed)
        for name, gs in zip(names, (base, candidate), strict=True)
    }
    d = pairs.values("success")
    c = Comparison(
        base=names[0],
        candidate=names[1],
        tasks=len(pairs.tasks),
        deltas={
            name: pairs.delta(name, usecase.metrics, level, seed)
            for name in dict.fromkeys(compared)
        },
        better=[t for t, x in d.items() if x > ZERO],
        worse=[t for t, x in d.items() if x < -ZERO],
        summaries=summaries,
        level=level,
        left_out=sorted(by_task(base).keys() - set(pairs.tasks)),
    )
    c.decision, c.reasons = _decide(usecase, c, pairs, step, objective)
    question = {"step": step, "objective": objective, "level": level, "seed": seed}
    if why := _broken_runs_decide(usecase, c, base, candidate, question):
        c.decision, c.reasons = "inconclusive", [why]
    return c


def _broken_runs_decide(
    usecase: UseCase,
    c: Comparison,
    base: Sequence[Grade],
    candidate: Sequence[Grade],
    question: Mapping[str, Any],
) -> str | None:
    """Why a decision does not hold: it changes when the runs that the provider broke are left
    out. Such a run says nothing about a harness. None when the decision holds."""
    broken = [sum(g.episode.infra_error and not g.dropped for g in gs) for gs in (base, candidate)]
    if not any(broken) or c.decision == "inconclusive":
        return None
    try:
        other = compare(usecase, _whole_runs(base), _whole_runs(candidate), **question).decision
    except ValueError:  # no task has a whole run of both harnesses
        other = "inconclusive"
    if other == c.decision:
        return None
    return (
        f"{c.decision} only because broken runs count as failed ({broken[0]} of {c.base},"
        f" {broken[1]} of {c.candidate}); if the provider broke them, run them again with"
        " resume=True"
    )


def _whole_runs(grades: Sequence[Grade]) -> list[Grade]:
    """The grades with every infrastructure error left out of the rates."""
    return [replace(g, dropped=g.dropped or g.episode.infra_error) for g in grades]


def check_sides(*sides: Sequence[Grade]) -> None:
    for grades in sides:
        if len({g.episode.harness for g in grades}) != 1:
            raise ValueError("each side holds the grades of one harness; split with by_harness()")
        seen = Counter((g.task.id, g.episode.trial) for g in grades)
        if twice := [key for key, n in seen.items() if n > 1]:
            raise ValueError(f"task {twice[0][0]!r}, trial {twice[0][1]} appears twice")
    tasks = [{g.task.id for g in grades} for grades in sides]
    if odd := set.union(*tasks) - set.intersection(*tasks):
        raise ValueError(f"the harnesses must run the same tasks: {', '.join(sorted(odd))}")


class _Pairs:
    """The usable runs of two harnesses on the tasks they share. ``k`` is the k of pass^k."""

    def __init__(
        self, base: Sequence[Grade], candidate: Sequence[Grade], k: int | None = None
    ) -> None:
        sides = [by_task(g for g in gs if not g.dropped) for gs in (base, candidate)]
        self.tasks = sorted(sides[0].keys() & sides[1].keys())
        if not self.tasks:
            raise ValueError("no task has a usable run of both harnesses")
        self.base, self.candidate = ({t: side[t] for t in self.tasks} for side in sides)
        self.unit = {t: cluster(gs[0]) for t, gs in self.base.items()}
        self.sides = [
            [g for gs in side.values() for g in gs] for side in (self.base, self.candidate)
        ]
        self.k = k or usual_trials(*self.sides)

    def values(self, name: str) -> dict[str, float]:
        """Candidate minus base on each task, for one of MEANS; empty when it is unknown."""
        if name in PER_RUN and any(unmeasured(gs, name) for gs in self.sides):
            return {}
        b, c = (task_values(gs, name, self.k) for gs in self.sides)
        return {t: c[t] - b[t] for t in self.tasks if t in b and t in c}

    def runs(self, good: Callable[[Grade], bool]) -> tuple[list[list[bool]], list[list[bool]]]:
        """Whether each run is good, task by task, for the base and for the candidate."""
        base, candidate = (
            [[good(g) for g in gs] for gs in side.values()] for side in (self.base, self.candidate)
        )
        return base, candidate

    def units(self, tasks: Mapping[str, float]) -> list[str]:
        return [self.unit[t] for t in tasks]

    def per_unit(self, values: Mapping[str, float]) -> list[float]:
        """The difference of each cluster, summed over its tasks: the independent values a
        sign-flip test needs. Their total is the one behind the mean over tasks."""
        sums: dict[str, float] = defaultdict(float)
        for t, x in values.items():
            sums[self.unit[t]] += x
        return list(sums.values())

    def delta(
        self, name: str, custom: Mapping[str, Metric], level: float, seed: int
    ) -> Delta | None:
        if name in MEANS:
            if not (d := self.values(name)):
                return None
            ci = mean_interval(list(d.values()), level=level, clusters=self.units(d))
            if name not in PER_RUN:  # the difference of two shares
                lo, hi = ci or (-1.0, 1.0)  # one task says nothing about others
                ci = max(-1.0, lo), min(1.0, hi)
            return (statistics.fmean(d.values()), ci) if ci else None
        metric = POOLED.get(name) or custom[name]
        b, c = (value(metric, gs) for gs in self.sides)
        if b is None or c is None:
            return None

        def difference(drawn: list[tuple[list[Grade], list[Grade]]]) -> float | None:
            b, c = (metric([g for pair in drawn for g in pair[i]]) for i in (0, 1))
            return None if b is None or c is None else c - b

        groups = [by_cluster(gs) for gs in self.sides]
        ci = bootstrap(
            [(groups[0][u], groups[1][u]) for u in groups[0]], difference, level=level, seed=seed
        )
        return (c - b, ci) if ci else None


def _decide(usecase: UseCase, c: Comparison, pairs: _Pairs, step: bool, objective: str) -> Outcome:
    """The rules both questions share, in order. Without clear evidence, keep the base. The
    numbers are those of the table in docs/decisions.md."""
    sb, sc = c.summaries.values()
    missed, base_missed = _missed(sc, usecase.gates), _missed(sb, usecase.gates)
    # Rule 1: the candidate misses a gate.
    if new := [why for m, why in missed.items() if not (step and m in base_missed)]:
        return "reject", new
    # Rule 2: a larger share of its runs has a violation.
    ran_b, ran_c = (s["episodes"] - s["dropped"] for s in (sb, sc))
    if sc["violations"] * ran_b > sb["violations"] * ran_c:
        return "reject", [
            f"more critical violations: {sc['violations']} of {ran_c} runs, against"
            f" {sb['violations']} of {ran_b}"
        ]
    # An unknown metric does not show that the base is below the bar.
    below = {m: why for m, why in base_missed.items() if measured(sb, m) is not None and not step}
    note = [f"the base misses the bar: {'; '.join(below.values())}"] if below else []
    # Rule 3: there are too few independent tasks.
    if (n := len(set(pairs.unit.values()))) < MIN_UNITS:
        what = _count(n, "task") if n == c.tasks else _count(n, "cluster") + " of tasks"
        return "inconclusive", [
            f"{what} cannot support a decision; keep the base and add independent tasks, at"
            f" least {MIN_UNITS} in all",
            *note,
        ]
    # Rule 4: success or a guardrail is worse than its limit, with the whole interval.
    worse, unsure = _guardrails(usecase, c.deltas, objective)
    lo, hi = c.ci
    runs_decide = step and objective == "success"  # the success interval is only reported
    if not _holds(hi, ">=", -usecase.margin) and not runs_decide:
        worse.insert(0, f"success is lower: {lo:+.3f} to {hi:+.3f}")
    if worse:
        return "reject", worse + note
    # Rule 5: the base misses a gate, and the candidate is better on it.
    if any(_improves(pairs, c, m, usecase.gates[m][0]) for m in below):
        held = _holds(lo, ">=", -usecase.margin)
        loss = [] if held else [f"success may be lower: {lo:+.3f} to {hi:+.3f}"]
        return "adopt", note + loss + unsure
    if runs_decide:
        decision, reasons = _success_step(c, pairs)
    elif step:
        decision, reasons = _objective_step(c, objective, usecase.margin)
    else:
        decision, reasons = _release(c, pairs, objective, usecase.margin)
    if decision == "adopt" and unsure:
        decision = "inconclusive"
        reasons[0] += ", but a guardrail may break; keep the base"
    if decision == "inconclusive":
        reasons += unsure
    elif decision == "adopt" and missed:
        reasons.append("still below the bar: " + "; ".join(missed.values()))
    return decision, reasons + [f"{why}; the difference may be chance" for why in note]


def _improves(pairs: _Pairs, c: Comparison, metric: str, op: str) -> bool:
    """Whether the candidate is better on the metric of a gate by more than chance. A gate
    is a bar for these tasks, so for passes and violations the runs decide, as in a step."""
    if metric in ("success", "pass^k"):
        return _significant(permutation_test(*pairs.runs(lambda g: g.passed)), c.level)
    if metric == "violations":
        return _significant(permutation_test(*pairs.runs(lambda g: not g.violations)), c.level)
    delta = c.deltas.get(metric)  # there is none for the other counts, such as infra_errors
    return delta is not None and (delta[1][0] > 0 if op == ">=" else delta[1][1] < 0)


def _guardrails(
    usecase: UseCase, deltas: Mapping[str, Delta | None], objective: str
) -> tuple[list[str], list[str]]:
    """The guardrails that are broken and the ones that may be."""
    broken, unsure = [], []
    for name, (op, limit) in usecase.guardrails.items():
        own = name == objective != "success"  # the objective decides its own direction
        delta = deltas[name]
        if delta is None:
            unsure += [] if own else [f"{name} could not be compared"]
            continue
        lo, hi = delta[1]
        near, far = (lo, hi) if op == "<=" else (hi, lo)
        span = f"{name} changes by {_num(name, lo)} to {_num(name, hi)}"
        if not _holds(near, op, limit):  # the whole interval is past the limit
            broken.append(f"{span}, past its limit {op} {limit:+g}")
        elif not own and not _holds(far, op, limit):
            unsure.append(f"{span}, which may pass its limit {op} {limit:+g}")
    return broken, unsure


def _more_successful(c: Comparison, pairs: _Pairs) -> tuple[bool, str]:
    """Whether success is higher on tasks like these by more than chance, and the reason."""
    lo, hi = c.ci
    if lo <= 0:
        return False, (
            f"success difference {lo:+.3f} to {hi:+.3f} does not establish a benefit; keep the base"
        )
    p = sign_flip_test(pairs.per_unit(pairs.values("success")))
    if _significant(p, c.level):
        return True, f"success is higher: {lo:+.3f} to {hi:+.3f}"
    return False, (
        f"success is higher on average ({lo:+.3f} to {hi:+.3f}), but too few tasks changed"
        f" to rule out chance: {_count(len(c.better), 'task')} better, {len(c.worse)} worse,"
        f" p = {p:.3f}; keep the base"
    )


def _release(c: Comparison, pairs: _Pairs, objective: str, margin: float) -> Outcome:
    """Adopt a candidate that is more successful, or cheaper and no worse. Another objective
    takes the place of the cost."""
    # Rule 6: it is more successful.
    higher, why = _more_successful(c, pairs)
    if higher:
        return "adopt", [why]
    # Rule 7: it is cheaper, and a success loss above the margin is ruled out. Else rule 8.
    name = "cost_per_task" if objective == "success" else objective
    delta = c.deltas[name]
    if delta is None or delta[1][1] >= 0:
        unknown = [f"{name} could not be compared"] if not delta and objective != "success" else []
        return "inconclusive", [why, *unknown]
    lower = "cheaper per task" if name == "cost_per_task" else f"{name} is lower"
    lower += " ({} to {})".format(*(_num(name, x) for x in delta[1]))
    # "No worse" needs a bound on a loss that these tasks may not have shown.
    d = pairs.values("success")
    bound = mean_interval(
        list(d.values()), level=c.level, clusters=pairs.units(d), bounds=(-1.0, 1.0)
    )
    loss = -bound[0] if bound else 1.0
    if not _holds(loss, "<=", margin):
        only = (
            f"{c.tasks} tasks cannot rule out a success loss of {loss:.3f}; the margin is"
            f" {margin:g}"
            if margin
            else "with a margin of 0 that alone is not enough"
        )
        only = f"{lower}, but {only}; keep the base"
        return "inconclusive", [why, only] if c.ci[0] > 0 else [only]
    return "adopt", [
        f"{lower}, and a success loss above {loss:.3f} is ruled out; the margin is {margin:g}"
    ]


def _success_step(c: Comparison, pairs: _Pairs) -> Outcome:
    """Adopt a step that raises success by more than repeated runs differ and breaks no
    task. The question is about these tasks, so the runs decide, not the interval."""
    runs = pairs.runs(lambda g: g.passed)
    broken = sum(  # on one task, that the base passes more often than the candidate
        _significant(permutation_test([r], [b]), c.level) for b, r in zip(*runs, strict=True)
    )
    if broken:
        return "reject", [
            f"{_count(broken, 'task')} {'fail' if broken > 1 else 'fails'} runs"
            f" {'they' if broken > 1 else 'it'} passed with the base, by more than run noise"
            " explains; keep the base"
        ]
    lo, hi = c.ci
    if c.diff <= ZERO:
        return "inconclusive", [
            f"success difference {lo:+.3f} to {hi:+.3f} does not establish a benefit; keep the base"
        ]
    p = permutation_test(*runs)
    gain = f"success is higher by {c.diff:+.3f} (interval {lo:+.3f} to {hi:+.3f})"
    counts = f"{_count(len(c.better), 'task')} better, {len(c.worse)} worse, " + (
        f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"
    )
    if not _significant(p, c.level):
        return "inconclusive", [
            f"{gain}, but the difference between runs does not support the gain: {counts};"
            " keep the base"
        ]
    return "adopt", [f"{gain}: {counts}"]


def _objective_step(c: Comparison, name: str, margin: float) -> Outcome:
    """Adopt a step that lowers ``name`` while success holds on these tasks."""
    lo, hi = c.ci
    held = f"success holds: {lo:+.3f} to {hi:+.3f}, no lower than -{margin:g}"
    if not _holds(lo, ">=", -margin):
        if c.worse:
            return "inconclusive", [
                f"success may be lower by more than {margin:g}: {lo:+.3f} to {hi:+.3f}; keep the"
                " base"
            ]
        held = "success holds: no task is worse"  # gains alone widen the interval
    delta = c.deltas[name]
    if delta is None:
        return "inconclusive", [f"{name} could not be compared; keep the base", held]
    span = f"{_num(name, delta[1][0])} to {_num(name, delta[1][1])}"
    if delta[1][1] >= 0:
        return "inconclusive", [
            f"{name} changes by {span}, which does not establish a decrease; keep the base",
            held,
        ]
    return "adopt", [f"{name} is lower: {span}", held]


@dataclass(frozen=True)
class Rank:
    """One harness among several. The evidence allows any place from best to worst."""

    harness: str
    metric: str  # with the k that was used, for pass^k
    value: float
    ci: Interval | None
    best: int
    worst: int
    beats: tuple[str, ...]  # the harnesses it is better than, after Holm's adjustment


def rank(
    usecase: UseCase,
    grades: Mapping[str, Sequence[Grade]],
    *,
    metric: str = "success",
    level: float = 0.95,
) -> list[Rank]:
    """Order several harnesses on a metric that averages over tasks, best first.

    Every pair is compared on the tasks both ran. With five harnesses there are ten pairs,
    and one in twenty differs by chance, so the p-values are adjusted for the number of
    pairs. The best place of a harness is one plus the number of harnesses that beat it.
    For success and pass^k, a pair differs when the t-test and the sign-flip test both say
    so, as in compare()."""
    check_level(level)
    usecase.validate()
    if metric not in MEANS:
        raise ValueError(f"rank on one of {', '.join(MEANS)}, not {metric!r}")
    if not grades:
        raise ValueError("no harness to rank")
    check_sides(*grades.values())
    usable = {name: [g for g in gs if not g.dropped] for name, gs in grades.items()}
    k = usual_trials(*usable.values())
    values: dict[str, tuple[float, Interval | None]] = {}
    for name, runs in usable.items():
        mean, ci = mean_metric(runs, metric, k, level=level)
        if mean is None or (metric in PER_RUN and unmeasured(runs, metric)):
            raise ValueError(f"{metric} is unknown for {name}")
        values[name] = mean, ci
    sign = -1 if metric in LOWER_IS_BETTER else 1
    couples = list(combinations(grades, 2))
    gains, p_values = [], []
    for a, b in couples:
        gain, p = _pair_test(_Pairs(grades[a], grades[b], k), metric)
        gains.append(sign * gain)
        p_values.append(p)
    beats: dict[str, list[str]] = {name: [] for name in grades}
    for (a, b), gain, p in zip(couples, gains, holm(p_values), strict=True):
        if _significant(p, level):
            winner, loser = (b, a) if gain > 0 else (a, b)
            beats[winner].append(loser)
    return [
        Rank(
            name,
            f"pass^{k}" if metric == "pass^k" else metric,
            *values[name],
            best=1 + sum(name in lost for lost in beats.values()),
            worst=len(grades) - len(beats[name]),
            beats=tuple(beats[name]),
        )
        for name in sorted(grades, key=lambda n: -sign * values[n][0])
    ]


def _pair_test(pairs: _Pairs, metric: str) -> tuple[float, float]:
    """The mean difference, second minus first, and the p-value that it is zero."""
    d = pairs.values(metric)
    if len(set(pairs.units(d))) < MIN_UNITS:
        return 0.0, 1.0
    gain, p = statistics.fmean(d.values()), mean_test(list(d.values()), pairs.units(d))
    if metric not in PER_RUN:  # few distinct values, so the t-test alone is too quick
        p = max(p, sign_flip_test(pairs.per_unit(d)))
    return gain, p


def _num(name: str, v: float) -> str:
    return f"{v:+.{decimals(name)}f}"


def _count(n: int, what: str) -> str:
    return f"{n} {what}{'s' * (n != 1)}"
