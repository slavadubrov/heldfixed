"""How many tasks and runs an evaluation needs before it can show a difference.

A plan computes the chance that compare() adopts a more successful candidate. It assumes that
a changed task goes from never to always passing, or back. docs/decisions.md compares the
plans with simulated evaluations.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, floor, lgamma, log, log1p, sqrt

from heldfixed.core import Grade
from heldfixed.decisions import MIN_UNITS, check_sides
from heldfixed.metrics import by_task
from heldfixed.stats import ZERO, check_level, mean_interval, t_quantile

# How often two runs of one harness on one task end differently: 9% in a public archive of
# 780 runs of five coding harnesses on 51 tasks.
RERUN = 0.10


def tasks_needed(
    difference: float,
    trials: int,
    *,
    rerun: float = RERUN,
    between: float = 0.0,
    power: float = 0.8,
    level: float = 0.95,
) -> int:
    """The number of independent tasks, each run ``trials`` times by both harnesses, that
    show a success difference of ``difference`` with the chance ``power``.

    ``rerun`` is how often two runs of one harness on one task end differently. ``between``
    is how often a run of one harness and a run of the other do. disagreement() measures
    both in a pilot. The plan assumes that no task is lost, unless ``between`` shows more
    disagreement than the gain explains. More trials lower only the part of the noise that
    comes from ``rerun``, so tasks help more than trials."""
    if not 0.01 <= difference <= 1:
        raise ValueError(f"the difference is a share from 0.01 to 1, not {difference}")
    plan = _Plan(trials, rerun, between, power, level)
    few, enough = MIN_UNITS - 1, MIN_UNITS
    while not plan.shows(difference, enough):
        few, enough = enough, 2 * enough
    while enough - few > 1:
        middle = (few + enough) // 2
        few, enough = (few, middle) if plan.shows(difference, middle) else (middle, enough)
    return enough


def smallest_difference(
    tasks: int,
    trials: int,
    *,
    rerun: float = RERUN,
    between: float = 0.0,
    power: float = 0.8,
    level: float = 0.95,
) -> float:
    """The smallest success difference that ``tasks`` independent tasks show with the chance
    ``power``. It answers tasks_needed() the other way round, with the same arguments."""
    if tasks < MIN_UNITS:
        raise ValueError(f"a comparison needs at least {MIN_UNITS} tasks, not {tasks}")
    plan = _Plan(trials, rerun, between, power, level)
    if not plan.shows(1.0, tasks):
        raise ValueError(f"{tasks} tasks cannot show any difference at the level {level:g}")
    lo, hi = 0.0, 1.0
    for _ in range(20):
        middle = (lo + hi) / 2
        lo, hi = (lo, middle) if plan.shows(middle, tasks) else (middle, hi)
    return hi


@dataclass(frozen=True)
class _Plan:
    trials: int
    rerun: float
    between: float
    power: float
    level: float

    def __post_init__(self) -> None:
        if self.trials < 1:
            raise ValueError(f"trials must be at least 1, not {self.trials}")
        if not (0 <= self.rerun <= 1 and 0 <= self.between <= 1):
            raise ValueError("rerun and between are shares from 0 to 1")
        if not 0 < self.power <= 0.999:
            raise ValueError(f"power is a chance above 0 and up to 0.999, not {self.power}")
        check_level(self.level)

    def shows(self, difference: float, tasks: int) -> bool:
        # The mean square of a task's difference is what the two harnesses disagree on, and
        # the noise of the runs. Tasks that all change by 1, up or down, have the same one.
        change = max(difference, self.between - self.rerun) + self.rerun / self.trials
        change = min(1.0, change)
        gain = (change + difference) / 2
        return _adopted(tasks, change, gain / change, self.level) >= self.power


def _adopted(n: int, change: float, gain: float, level: float) -> float:
    """The chance that compare() finds higher success on ``n`` tasks. Each task changes with
    the chance ``change``, and a changed task is gained with the chance ``gain``."""
    t, total = t_quantile(level, n - 1), 0.0
    reach = 6 * sqrt(n * change * (1 - change)) + 1  # numbers outside it are too rare
    for m in range(max(1, int(n * change - reach)), min(n, int(n * change + reach)) + 1):
        # The fewest gains among m changes that put the t interval above 0, and then the
        # fewest that the sign-flip test accepts.
        wins = floor((m + t * sqrt(m * n / (n - 1 + t * t))) / 2) + 1
        while wins <= m and 2 * _at_least(wins, m, 0.5) > 1 - level + ZERO:
            wins += 1
        total += _exactly(m, n, change) * _at_least(wins, m, gain)
    return total


def _exactly(k: int, n: int, p: float) -> float:
    """The chance of ``k`` successes in ``n`` independent trials."""
    if p in (0, 1):
        return float(k == n * p)
    ways = lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)
    return exp(ways + k * log(p) + (n - k) * log1p(-p))


def _at_least(k: int, n: int, p: float) -> float:
    """The chance of ``k`` or more. A long sum is slow, and the normal curve gives the chances
    that a plan asks for within 0.002 of it."""
    if n > 300 and p < 1:
        return 1 - statistics.NormalDist(n * p, sqrt(n * p * (1 - p))).cdf(k - 0.5)
    return sum(_exactly(i, n, p) for i in range(k, n + 1))


def smallest_margin(tasks: int, *, level: float = 0.95) -> float:
    """The smallest margin under which ``tasks`` independent tasks can show that a cheaper
    harness is no worse, even when both harnesses pass exactly the same tasks."""
    bound = mean_interval([0.0] * tasks, level=level, bounds=(-1.0, 1.0))
    return -bound[0] if bound else 1.0


def disagreement(a: Sequence[Grade], b: Sequence[Grade] | None = None) -> float | None:
    """The share of pairs of runs of one task that end differently, averaged over tasks:
    pairs of two runs of ``a``, or of one run of ``a`` and one of ``b``. None when no task
    has such a pair."""
    pair = (a, a if b is None else b)
    for side in pair:
        check_sides(side)
    passes, others = ({t: [g.passed for g in gs] for t, gs in by_task(x).items()} for x in pair)
    shares = []
    for t in passes.keys() & others.keys():
        n, p, q = len(passes[t]), statistics.fmean(passes[t]), statistics.fmean(others[t])
        if b is not None:
            shares.append(p * (1 - q) + q * (1 - p))
        elif n > 1:
            shares.append(2 * p * (1 - p) * n / (n - 1))  # pairs of two different runs
    return statistics.fmean(shares) if shares else None
