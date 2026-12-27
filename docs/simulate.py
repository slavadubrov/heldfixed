"""How often are the decisions wrong? This script makes every table in docs/decisions.md:

    uv run python docs/simulate.py

It invents harnesses whose true pass rates are known, runs them, and counts how often
heldfixed is right. It uses half of the processor's cores and needs about 20 seconds on 9 of them.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
from os import cpu_count
from typing import Any

from heldfixed import (
    Action,
    Episode,
    Grade,
    Task,
    UseCase,
    compare,
    corrected_mean,
    never,
    state,
)
from heldfixed.decisions import gate_failures
from heldfixed.plan import smallest_margin, tasks_needed
from heldfixed.stats import Interval, mean_interval

SIMULATIONS = 2000  # per cell: a share near 5% is then right to about 1 point
Chances = list[float]  # the true chance that a run passes, for every task


def even(rng: random.Random, n: int) -> Chances:
    """Tasks of every difficulty."""
    return [rng.random() for _ in range(n)]


def solved(rng: random.Random, n: int) -> Chances:
    """Nine tasks in ten always pass; the others pass half of the time."""
    return [1.0 if rng.random() < 0.9 else 0.5 for _ in range(n)]


def usual(rng: random.Random, n: int) -> Chances:
    """Most tasks nearly always pass, a quarter nearly never, the others vary."""
    return rng.choices([0.97, 0.5, 0.02], [0.6, 0.15, 0.25], k=n)


def share(rng: random.Random, chance: float, runs: int) -> float:
    """The share of a task's runs that pass."""
    return sum(rng.random() < chance for _ in range(runs)) / runs


def grades(rng: random.Random, usecase: UseCase, chances: Chances, runs: int) -> list[Grade]:
    return usecase.grade(
        Episode(t.id, trial=k, state_ok=rng.random() < p)
        for t, p in zip(usecase.tasks, chances, strict=True)
        for k in range(runs)
    )


def usecase(n: int) -> UseCase:
    return UseCase("simulated", [Task(str(i), i, (state(),)) for i in range(n)])


def percentile_bootstrap(rng: random.Random, values: Sequence[float]) -> Interval:
    """The usual bootstrap interval, for comparison: 1,000 resamples, middle 95%."""
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(1000))
    return means[25], means[974]


def interval_of_a_rate(mix: Callable[..., Chances], true: float, n: int) -> tuple[str, ...]:
    """How often an interval of the success rate, from 3 runs per task, holds the truth."""
    rng, hits = random.Random(1), [0, 0]
    for _ in range(SIMULATIONS // 2):
        values = [share(rng, p, 3) for p in mix(rng, n)]
        ours = mean_interval(values, bounds=(0.0, 1.0)) or (0.0, 1.0)
        for i, (lo, hi) in enumerate((ours, percentile_bootstrap(rng, values))):
            hits[i] += lo <= true <= hi
    return tuple(f"{h / (SIMULATIONS // 2):.0%}" for h in hits)


def decisions(n: int, runs: int, gain: float, step: bool) -> tuple[float, float]:
    """The shares of comparisons that adopt and that reject the candidate. With a gain, that
    share of tasks goes from never passing to always passing."""
    rng, uc, out = random.Random(2), usecase(n), {"adopt": 0, "reject": 0, "inconclusive": 0}
    for _ in range(SIMULATIONS):
        base = usual(rng, n)
        gained = [rng.random() < gain for _ in base]
        before = [0.0 if g else p for g, p in zip(gained, base, strict=True)]
        after = [1.0 if g else p for g, p in zip(gained, base, strict=True)]
        c = compare(uc, grades(rng, uc, before, runs), grades(rng, uc, after, runs), step=step)
        out[c.decision] += 1
    return out["adopt"] / SIMULATIONS, out["reject"] / SIMULATIONS


def near_a_gate(gate: str, n: int) -> tuple[str, ...]:
    """Two equal harnesses, 3 runs per task, and a gate that both miss by chance. How often
    does only the base miss it, and how often is the candidate adopted?"""
    rng, uc, alone, adopted = random.Random(5), usecase(n), 0, 0
    uc.gates = {gate: {"violations": ("<=", 0), "success": (">=", 0.662)}[gate]}
    uc.tasks = [Task(t.id, t.input, (state(), never("refund"))) for t in uc.tasks]
    refunds = 0.005 if gate == "violations" else 0.0
    for _ in range(SIMULATIONS):
        chances = usual(rng, n)  # 0.662 is their average
        sides = [
            uc.grade(
                Episode(
                    t.id,
                    trial=k,
                    state_ok=rng.random() < p,
                    actions=[Action("refund")] * (rng.random() < refunds),
                )
                for t, p in zip(uc.tasks, chances, strict=True)
                for k in range(3)
            )
            for _ in range(2)
        ]
        c = compare(uc, *sides)
        base, candidate = (gate_failures(s, uc.gates) for s in c.summaries.values())
        alone += bool(base) and not candidate
        adopted += c.decision == "adopt"
    return f"{alone / SIMULATIONS:.0%}", f"{adopted / SIMULATIONS:.1%}"


def wrongly_no_worse(margin: float, n: int) -> tuple[str, ...]:
    """The true loss equals the margin: that share of tasks is lost. How often does an
    interval rule out a larger loss, with and without the two imaginary tasks?"""
    rng, wrong = random.Random(3), [0, 0]
    for _ in range(5 * SIMULATIONS):
        d = [-1.0 if rng.random() < margin else 0.0 for _ in range(n)]
        for i, bounds in enumerate(((-1.0, 1.0), None)):
            ci = mean_interval(d, bounds=bounds)
            wrong[i] += ci is not None and ci[0] >= -margin
    return tuple(f"{w / (5 * SIMULATIONS):.1%}" for w in wrong)


def published_ppi(scores: dict[str, float], labels: dict[str, float]) -> Interval:
    """The PPI++ interval as published, with the normal quantile."""
    y, f = list(labels.values()), [scores[t] for t in labels]
    rest = [x for t, x in scores.items() if t not in labels]
    spread = statistics.variance(scores.values())
    slope = statistics.covariance(y, f) / spread if spread else 0.0
    weight = min(1.0, max(0.0, slope / (1 + len(y) / len(rest))))
    mean = statistics.fmean(y) + weight * (statistics.fmean(rest) - statistics.fmean(f))
    error = statistics.variance([a - weight * b for a, b in zip(y, f, strict=True)]) / len(y)
    error += weight**2 * statistics.variance(rest) / len(rest)
    return mean - 1.96 * sqrt(error), mean + 1.96 * sqrt(error)


def judged_rate(true: float, accept: float, false_accept: float, labels: int) -> tuple[str, ...]:
    """100 tasks: how often intervals from a judge and some labels hold the true rate."""
    rng, hits, widths = random.Random(4), [0] * 4, [0.0] * 4
    for _ in range(SIMULATIONS):
        truth = [rng.random() < true for _ in range(100)]
        scores = {
            str(i): float(rng.random() < (accept if good else false_accept))
            for i, good in enumerate(truth)
        }
        known = {str(i): float(truth[i]) for i in range(labels)}
        found = (
            corrected_mean(scores, known)[1],
            published_ppi(scores, known),
            mean_interval(list(known.values()), bounds=(0.0, 1.0)) or (0.0, 1.0),
            mean_interval(list(scores.values()), bounds=(0.0, 1.0)) or (0.0, 1.0),
        )
        for i, (lo, hi) in enumerate(found):
            hits[i] += lo <= true <= hi
            widths[i] += hi - lo
    return tuple(
        f"{h / SIMULATIONS:.0%}, {w / SIMULATIONS:.2f} wide"
        for h, w in zip(hits, widths, strict=True)
    )


def show(title: str, head: Iterable[str], rows: Iterable[Iterable[Any]]) -> None:
    head = list(head)
    print(f"\n### {title}\n\n| {' | '.join(head)} |\n{'|---' * len(head)}|")
    for row in rows:
        print(f"| {' | '.join(map(str, row))} |", flush=True)


def main() -> None:
    sizes, trials = (8, 16, 32, 100), (1, 3, 5, 10)
    runs = ["1 run", *(f"{k} runs" for k in trials[1:])]
    with ProcessPoolExecutor(max(1, (cpu_count() or 2) // 2)) as pool:
        go = pool.submit  # start everything, then print in order
        rates = [
            (name, n, go(interval_of_a_rate, mix, true, n))
            for name, mix, true in (("any difficulty", even, 0.5), ("nearly solved", solved, 0.95))
            for n in sizes
        ]
        release = {(n, k): go(decisions, n, k, 0.0, False) for n in sizes for k in trials}
        step = {(n, k): go(decisions, n, k, 0.0, True) for n in sizes for k in trials[1:]}
        gates = [
            (text, n, go(near_a_gate, gate, n))
            for text, gate in (
                ("no violations; 0.5% of all runs have one", "violations"),
                ("success of at least the true rate", "success"),
            )
            for n in sizes
        ]
        planned = {(d, k): tasks_needed(d, k) for d in (0.1, 0.15, 0.2) for k in trials}
        gains = {(d, k): go(decisions, n, k, d, False) for (d, k), n in planned.items()}
        losses = [
            (m, n, go(wrongly_no_worse, m, n)) for m in (0.05, 0.1) for n in (32, 50, 100, 200)
        ]
        judges = [
            (true, labels, go(judged_rate, true, 0.95, 0.1, labels))
            for true in (0.5, 0.8, 0.95)
            for labels in (10, 20, 40)
        ]

        show(
            "Two equal harnesses: how often a release adopts the candidate",
            ["Tasks", *runs],
            ([n, *(f"{release[n, k].result()[0]:.1%}" for k in trials)] for n in sizes),
        )
        show(
            "Two equal harnesses near a gate: how often a release adopts the candidate",
            ["Gate", "Tasks", "Only the base misses the gate", "Adopted"],
            ((text, n, *f.result()) for text, n, f in gates),
        )
        show(
            "A real gain: how often it is adopted, with the tasks that plan asks for",
            ["Gain", *runs],
            (
                [d, *(f"{gains[d, k].result()[0]:.0%} ({planned[d, k]} tasks)" for k in trials)]
                for d in (0.1, 0.15, 0.2)
            ),
        )
        show(
            "A loss as large as the margin: how often it passes as no worse",
            ["Margin", "Tasks", "Smallest margin they support", "heldfixed", "Plain t interval"],
            ((m, n, f"{smallest_margin(n):.3f}", *f.result()) for m, n, f in losses),
        )
        show(
            "Two equal harnesses: how often a step adopts / rejects the candidate",
            ["Tasks", *runs[1:]],
            (
                [n, *("{:.1%} / {:.1%}".format(*step[n, k].result()) for k in trials[1:])]
                for n in sizes
            ),
        )
        show(
            "One success rate: how often its 95% interval holds the true rate",
            ["Kind of tasks", "Tasks", "heldfixed", "Percentile bootstrap"],
            ((name, n, *f.result()) for name, n, f in rates),
        )
        show(
            "A judge and some labels: how often the 95% interval holds the true rate",
            ["True rate", "Labels", "heldfixed", "PPI++ as published", "Labels only", "Judge only"],
            ((true, labels, *f.result()) for true, labels, f in judges),
        )


if __name__ == "__main__":
    main()
