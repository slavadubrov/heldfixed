"""The numbers every harness evaluation reports, with intervals computed over tasks.

Repeated runs of one task say little about other tasks, so the unit of every interval is
the task, or a cluster of related tasks. A metric that averages over tasks gets Student's
t interval. A percentile, a ratio or a use-case metric gets a bootstrap interval.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from math import comb, isfinite
from typing import Any

from heldfixed.core import Episode, Grade
from heldfixed.stats import Interval, bootstrap, mean_interval, percentile

Metric = Callable[[list[Grade]], float | None]

# Metrics where a smaller value is better; every other metric is better when larger.
LOWER_IS_BETTER = frozenset(
    {
        "violations",
        "cost_per_task",
        "cost_per_success",
        "latency_p50",
        "latency_p95",
        "calls_per_task",
        "tokens_per_task",
        "infra_errors",
        "unknown_verdicts",
        "unknown_cost",
    }
)


COSTS = ("cost_per_task", "cost_per_success")
_DECIMALS = dict.fromkeys(COSTS, 5) | {
    "latency_p50": 2,
    "latency_p95": 2,
    "calls_per_task": 2,
    "tokens_per_task": 0,
}


def decimals(name: str) -> int:
    """The decimals that show a value of the metric."""
    return _DECIMALS.get(name, 3)


def _group[K: Hashable](grades: Iterable[Grade], key: Callable[[Grade], K]) -> dict[K, list[Grade]]:
    out: dict[K, list[Grade]] = defaultdict(list)
    for g in grades:
        out[key(g)].append(g)
    return dict(out)


def by_task(grades: Iterable[Grade]) -> dict[str, list[Grade]]:
    return _group(grades, lambda g: g.task.id)


def by_harness(grades: Iterable[Grade]) -> dict[str, list[Grade]]:
    """The grades of each harness, in the order the harnesses first appear."""
    return _group(grades, lambda g: g.episode.harness)


def by_tag(grades: Iterable[Grade]) -> dict[str, list[Grade]]:
    """The grades of each kind of task. A task with two tags counts under both."""
    out: dict[str, list[Grade]] = defaultdict(list)
    for g in grades:
        for tag in g.task.tags or ("untagged",):
            out[tag].append(g)
    return dict(out)


def by_cluster(grades: Iterable[Grade]) -> dict[str, list[Grade]]:
    """The independent units of the evaluation: clusters, and tasks that have none."""
    return _group(grades, cluster)


def cluster(g: Grade) -> str:
    return f"cluster {g.task.cluster}" if g.task.cluster else f"task {g.task.id}"


def pass_hat_k(grades: Iterable[Grade], k: int) -> float:
    """pass^k: the chance that k independent trials of a task all pass, averaged over
    tasks. With n trials and c passes the unbiased estimate is C(c, k) / C(n, k)."""
    return statistics.fmean(_choose(grades, k, lambda n, c: comb(c, k) / comb(n, k)).values())


def pass_at_k(grades: Iterable[Grade], k: int) -> float:
    """pass@k: the chance that at least one of k trials passes, averaged over tasks.
    Useful only when something reliable picks the passing trial, such as a test suite."""
    return statistics.fmean(
        _choose(grades, k, lambda n, c: 1 - comb(n - c, k) / comb(n, k)).values()
    )


def _choose(grades: Iterable[Grade], k: int, f: Callable[[int, int], float]) -> dict[str, float]:
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    out = {}
    for t, gs in by_task(grades).items():
        if len(gs) < k:
            raise ValueError(f"task {t} has {len(gs)} trials, fewer than k={k}")
        out[t] = f(len(gs), sum(g.passed for g in gs))
    return out


def _tokens(e: Episode) -> int | None:
    if e.input_tokens is None or e.output_tokens is None:
        return None
    return e.input_tokens + e.output_tokens


def _cost_per_success(grades: list[Grade]) -> float | None:
    """Total cost divided by passing runs; unknown while any run's cost is unknown."""
    known = [g.episode.cost_usd for g in grades if g.episode.cost_usd is not None]
    passes = sum(g.passed for g in grades)
    return sum(known) / passes if passes and len(known) == len(grades) else None


def _latency(p: float) -> Metric:
    """The p-th percentile of run latency; unknown while any run's latency is unknown."""

    def f(grades: list[Grade]) -> float | None:
        known = [g.episode.latency_s for g in grades if g.episode.latency_s is not None]
        return percentile(known, p) if len(known) == len(grades) else None

    return f


# Means over tasks of one number per run.
PER_RUN: dict[str, Callable[[Episode], float | None]] = {
    "cost_per_task": lambda e: e.cost_usd,
    "calls_per_task": lambda e: e.model_calls,
    "tokens_per_task": _tokens,
}
MEANS = ("success", "pass^k", *PER_RUN)
# Metrics of the pooled runs. A resample pools the runs of the tasks it drew.
POOLED: dict[str, Metric] = {
    "cost_per_success": _cost_per_success,
    "latency_p50": _latency(50),
    "latency_p95": _latency(95),
}
COUNTS = ("violations", "infra_errors", "unknown_verdicts", "unknown_cost")
# What else a summary holds.
_FACTS = ("tasks", "clusters", "trials", "k", "episodes", "dropped", "violation_tasks", "models")


def check_names(custom: Iterable[str]) -> None:
    """Raise ValueError for a use-case metric that would replace a part of a summary."""
    taken = {*MEANS, *POOLED, *COUNTS, *_FACTS}
    if bad := [name for name in custom if name in taken or name.endswith("_ci")]:
        raise ValueError(f"custom metric {bad[0]!r} replaces a required metric or interval")


def task_values(grades: Iterable[Grade], name: str, k: int = 1) -> dict[str, float]:
    """The value of one of MEANS on each task; the metric is their average. Empty when the
    metric is unknown. Tasks with fewer than k runs have no pass^k."""
    tasks = by_task(grades)
    if name == "success":
        return {t: statistics.fmean(g.passed for g in gs) for t, gs in tasks.items()}
    if name == "pass^k":
        enough = [g for gs in tasks.values() if len(gs) >= k for g in gs]
        return _choose(enough, k, lambda n, c: comb(c, k) / comb(n, k))
    out = {}
    for t, gs in tasks.items():
        known = [v for g in gs if (v := PER_RUN[name](g.episode)) is not None]
        if len(known) < len(gs) and name != "cost_per_task":  # unknown_cost counts the gaps
            return {}
        if known:
            out[t] = statistics.fmean(known)
    return out


def unmeasured(grades: Iterable[Grade], name: str) -> bool:
    """Whether any run lacks the number that one of PER_RUN averages."""
    return any(PER_RUN[name](g.episode) is None for g in grades)


def usual_trials(*harnesses: Iterable[Grade]) -> int:
    """The number of usable runs that most tasks have: the k of pass^k. For several
    harnesses, and on a tie, the smallest."""
    counts = (
        [len(gs) for gs in by_task(g for g in grades if not g.dropped).values()]
        for grades in harnesses
    )
    return min((n for c in counts for n in statistics.multimode(c)), default=1)


def value(metric: Metric, grades: list[Grade]) -> float | None:
    """A metric of pooled runs; None when it cannot be computed, as a share of nothing."""
    try:
        v = metric(grades)
    except (ArithmeticError, ValueError):
        return None
    return float(v) if v is not None and isfinite(v) else None  # it may be a NumPy number


def summarize(
    grades: Sequence[Grade],
    metrics: Mapping[str, Metric] | None = None,
    *,
    k: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """The required metrics of one harness, plus any use-case metrics in ``metrics``. Every
    rate, cost, latency, usage and use-case metric has a 95% interval: ``<name>_ci``.

    ``k`` is the k of pass^k, by default the number of runs that most tasks have. Pass one
    number for all harnesses when they ran different numbers of trials."""
    check_names(metrics or ())
    if not grades:
        raise ValueError("no graded episodes")
    if len(names := by_harness(grades)) > 1:
        raise ValueError(
            f"summarize takes one harness, got {sorted(names)}; split them with by_harness()"
        )
    runs = [g for g in grades if not g.dropped]
    if not runs:
        raise ValueError("every run ended in an infrastructure error and was dropped")
    units, usual = list(by_cluster(runs).values()), usual_trials(runs)
    k = k or usual
    s: dict[str, Any] = {
        "tasks": len(by_task(runs)),
        "clusters": len(units),
        "trials": usual,
        "k": k,
        "episodes": len(grades),
        "dropped": len(grades) - len(runs),
        "violations": sum(bool(g.violations) for g in grades),
        "violation_tasks": sorted({g.task.id for g in grades if g.violations}),
        "unknown_cost": sum(g.episode.cost_usd is None for g in runs),
        "infra_errors": sum(g.episode.infra_error for g in grades),
        "unknown_verdicts": sum(bool(g.unknown) for g in runs),
        "models": sorted({m for g in grades for m in g.episode.models}),
    }
    for name in MEANS:
        s[name], s[f"{name}_ci"] = mean_metric(runs, name, k)
    for name, metric in [*POOLED.items(), *(metrics or {}).items()]:
        s[name] = value(metric, runs)
        s[f"{name}_ci"] = None if s[name] is None else pooled_interval(units, metric, seed=seed)
    return s


def mean_metric(
    runs: Sequence[Grade], name: str, k: int, *, level: float = 0.95
) -> tuple[float | None, Interval | None]:
    """One of MEANS and its interval. None of them can be negative, and a share is at most 1."""
    values = task_values(runs, name, k)
    if not values:
        return None, None
    unit = {g.task.id: cluster(g) for g in runs}
    ci = mean_interval(
        list(values.values()),
        level=level,
        clusters=[unit[t] for t in values],
        bounds=None if name in PER_RUN else (0.0, 1.0),
    )
    return statistics.fmean(values.values()), ci and (max(0.0, ci[0]), ci[1])


def pooled_interval(
    units: Sequence[list[Grade]], metric: Metric, *, seed: int = 0
) -> Interval | None:
    """The bootstrap interval of a metric on the pooled runs of the units drawn. A metric
    that groups runs by task sees a task drawn twice as one task, so define use-case
    metrics per run, as a share or a mean over runs."""
    return bootstrap(units, lambda drawn: metric([g for gs in drawn for g in gs]), seed=seed)


def measured(summary: Mapping[str, Any], metric: str) -> float | None:
    """The value of a metric; None when it is unknown. A cost is unknown while the cost of
    any run is."""
    if metric in COSTS and summary.get("unknown_cost"):
        return None
    value = summary.get(metric)
    if not isinstance(value, int | float) or isinstance(value, bool) or not isfinite(value):
        return None
    return value


def pareto(
    summaries: Mapping[str, Mapping[str, Any]], *metrics: str, lower: str | Iterable[str] = ()
) -> list[str]:
    """The harnesses that no other one beats, which means: is at least as good on every
    metric and better on one. ``lower`` names custom metrics where smaller is better. A
    harness without one of the metrics is left out. The frontier uses point estimates;
    harnesses whose intervals overlap may swap places in another sample."""
    low = LOWER_IS_BETTER | ({lower} if isinstance(lower, str) else set(lower))
    points: dict[str, list[float]] = {}
    for name, s in summaries.items():
        values = [v for m in metrics if (v := measured(s, m)) is not None]
        if len(values) == len(metrics):
            points[name] = [-v if m in low else v for m, v in zip(metrics, values, strict=True)]
    if summaries and not points:
        raise ValueError(f"no harness has {' and '.join(metrics)}")

    def beats(a: list[float], b: list[float]) -> bool:
        return a != b and all(x >= y for x, y in zip(a, b, strict=True))

    return [name for name, p in points.items() if not any(beats(q, p) for q in points.values())]


def failures(grades: Iterable[Grade]) -> dict[str, dict[str, int]]:
    """For each task, how many runs failed each check: where to read the traces first."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for g in grades:
        for name in dict.fromkeys(g.failed + [f"unknown: {u}" for u in g.unknown]):
            out[g.task.id][name] += 1
    return {t: dict(c) for t, c in out.items()}
