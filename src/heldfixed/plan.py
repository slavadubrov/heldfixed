"""How many tasks and runs an evaluation needs before it can show a difference.

The formula is the one of Miller (arXiv 2411.00640) with Student's t in place of the normal
quantile. docs/decisions.md compares it with simulated evaluations.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from math import floor
from statistics import NormalDist

from heldfixed.compare import MIN_UNITS, check_sides
from heldfixed.core import Grade
from heldfixed.metrics import by_task
from heldfixed.stats import mean_interval, t_quantile

# How often two runs of one harness on one task end differently: 9% in a public archive of
# 780 runs of five coding harnesses on 51 tasks.
RERUN = 0.10


def tasks_needed(
    difference: float,
    trials: int,
    *,
    rerun: float = RERUN,
    between: float | None = None,
    power: float = 0.8,
    level: float = 0.95,
) -> int:
    """The number of independent tasks, each run ``trials`` times by both harnesses, that
    show a success difference of ``difference`` with the chance ``power``.

    ``rerun`` is how often two runs of one harness on one task end differently. ``between``
    is how often a run of one harness and a run of the other do. disagreement() measures
    both in a pilot. Without ``between`` the plan is cautious: it assumes that the gained
    tasks go from never passing to always passing. More trials lower only the part of the
    noise that comes from ``rerun``, so tasks help more than trials."""
    if not 0 < difference <= 1:
        raise ValueError(f"the difference is a share above 0 and up to 1, not {difference}")
    noise = _Noise(trials, rerun, between, power, level)
    # The number grows with 1 / difference squared. With few tasks Student's t adds some.
    n = max(MIN_UNITS, floor(noise.tasks(difference, 10_000)))
    while noise.tasks(difference, n) > n:
        n += 1
    return n


def smallest_difference(
    tasks: int,
    trials: int,
    *,
    rerun: float = RERUN,
    between: float | None = None,
    power: float = 0.8,
    level: float = 0.95,
) -> float:
    """The smallest success difference that ``tasks`` independent tasks show with the chance
    ``power``. It answers tasks_needed() the other way round, with the same arguments."""
    if tasks < MIN_UNITS:
        raise ValueError(f"a comparison needs at least {MIN_UNITS} tasks, not {tasks}")
    noise = _Noise(trials, rerun, between, power, level)
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if noise.tasks(mid, tasks) > tasks else (lo, mid)
    return hi


@dataclass(frozen=True)
class _Noise:
    trials: int
    rerun: float
    between: float | None
    power: float
    level: float

    def __post_init__(self) -> None:
        if self.trials < 1:
            raise ValueError(f"trials must be at least 1, not {self.trials}")
        between = self.rerun if self.between is None else self.between
        if not (0 <= self.rerun <= 1 and 0 <= between <= 1):
            raise ValueError("rerun and between are shares from 0 to 1")
        if not (0 < self.power < 1 and 0 < self.level < 1):
            raise ValueError("power and level lie between 0 and 1")

    def tasks(self, difference: float, n: int) -> float:
        """The tasks that show ``difference``, with the t quantile of ``n`` tasks."""
        # The mean square of a task's difference is what two harnesses disagree on beyond
        # what two runs of one harness do. Tasks that go from 0 to 1 make it the difference.
        square = difference if self.between is None else self.between - self.rerun
        variance = max(0.0, square - difference**2) + self.rerun / self.trials
        z = t_quantile(self.level, n - 1) + NormalDist().inv_cdf(self.power)
        return z * z * variance / difference**2


def smallest_margin(tasks: int, *, level: float = 0.95) -> float:
    """The smallest margin under which ``tasks`` independent tasks can show that a cheaper
    harness is no worse, even when both harnesses pass exactly the same tasks."""
    bound = mean_interval([0.0] * tasks, level=level, bounds=(-1.0, 1.0))
    return -bound[0] if bound else 1.0


def disagreement(a: Sequence[Grade], b: Sequence[Grade] | None = None) -> float:
    """The share of pairs of runs of one task that end differently, averaged over tasks:
    pairs of two runs of ``a``, or of one run of ``a`` and one of ``b``."""
    check_sides(a, *([b] if b is not None else []))
    passes = {t: [g.passed for g in gs] for t, gs in by_task(a).items()}
    shares = []
    if b is None:
        for runs in passes.values():
            n, c = len(runs), sum(runs)
            if n > 1:
                shares.append(2 * c * (n - c) / (n * (n - 1)))
    else:
        for t, gs in by_task(b).items():
            p, q = statistics.fmean(passes[t]), statistics.fmean(g.passed for g in gs)
            shares.append(p * (1 - q) + q * (1 - p))
    if not shares:
        raise ValueError("no task has two runs to compare")
    return statistics.fmean(shares)
