"""Measure a judge against labels a person wrote, and correct its scores with them.

A judge that passes bad runs raises the score of every harness it grades. Label a random
sample of runs without looking at the judge's verdicts, then use these two functions.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from math import sqrt
from typing import Any

from heldfixed.stats import Interval, bootstrap, mean_interval, t_quantile, wilson


def agreement(pairs: Iterable[tuple[Hashable, Hashable]]) -> dict[str, Any]:
    """``pairs`` are (judge's verdict, person's label) for the same runs, from different
    tasks where possible: the intervals treat every pair as independent.

    For pass and fail verdicts, a false accept is a run that the judge passed and the
    person failed: the error that lets a bad harness ship. Its rate is the share of the
    runs the person failed. ``kappa`` is Cohen's: agreement beyond what the shares of each
    verdict give by chance. A judge that could not decide (None) did not pass the run."""
    pairs = list(pairs)
    if not pairs:
        raise ValueError("no labelled pairs")
    verdicts, labels = {v for v, _ in pairs}, {label for _, label in pairs}
    if None in labels:
        raise ValueError("a label of a person is missing; leave that run out")
    n, agree, confusion = len(pairs), sum(v == label for v, label in pairs), Counter(pairs)
    kappa = _kappa(pairs)
    ci = None if kappa is None else bootstrap(pairs, _kappa)
    out: dict[str, Any] = {
        "n": n,
        "agree": agree,
        **_share("accuracy", agree, n),
        "kappa": kappa,
        "kappa_ci": ci if ci and ci[0] < ci[1] else None,  # no width without a mistake
        "confusion": {
            f"judge {v}, person {label}": c for (v, label), c in sorted(confusion.items(), key=str)
        },
    }
    if labels <= {True, False} and verdicts <= {True, False, None}:
        passed = sum(bool(label) for _, label in pairs)
        out["false_accepts"] = confusion[(True, False)]
        out["false_rejects"] = passed - confusion[(True, True)]
        out |= _share("false_accept_rate", out["false_accepts"], n - passed)
        out |= _share("false_reject_rate", out["false_rejects"], passed)
    return out


def _share(name: str, count: int, n: int) -> dict[str, Any]:
    return {name: count / n if n else None, f"{name}_ci": wilson(count, n)}


def _kappa(pairs: Sequence[tuple[Hashable, Hashable]]) -> float | None:
    n = len(pairs)
    verdicts, labels = Counter(v for v, _ in pairs), Counter(label for _, label in pairs)
    chance = sum(verdicts[c] * labels[c] for c in verdicts) / n**2
    accuracy = sum(v == label for v, label in pairs) / n
    return (accuracy - chance) / (1 - chance) if chance < 1 else None


def corrected_mean(
    scores: Mapping[str, float], labels: Mapping[str, float], *, level: float = 0.95
) -> tuple[float, Interval]:
    """The mean score a person would give, and its interval, from a judge's score of every
    task and a person's label of a random few.

    ``scores`` and ``labels`` map task ids to values from 0 to 1, such as the share of a
    task's runs that pass. The labels correct the judge's bias, and the judge narrows the
    interval by as much as it agrees with them: prediction-powered inference with a tuned
    weight (PPI++, Angelopoulos, Duchi and Zrnic, arXiv 2311.01453).

    With few labels the published interval is too narrow. This one uses Student's t and adds
    one imaginary false accept and one imaginary false reject; docs/decisions.md shows how
    often each covers the truth."""
    if unknown := labels.keys() - scores.keys():
        raise ValueError(f"the judge gave no score for {', '.join(sorted(unknown))}")
    if len(labels) < 2:
        raise ValueError("a correction needs at least two labels")
    if not all(0 <= x <= 1 for x in (*scores.values(), *labels.values())):
        raise ValueError("scores and labels are values from 0 to 1")
    y, f = list(labels.values()), [scores[t] for t in labels]
    rest = [x for t, x in scores.items() if t not in labels]
    mean = min(1.0, max(0.0, _powered(y, f, rest)[0]))
    if not rest:
        ci = mean_interval(y, level=level, bounds=(0.0, 1.0))
        assert ci is not None
        return mean, ci
    centre, error = _powered([*y, 0.0, 1.0], [*f, 1.0, 0.0], rest)
    half = t_quantile(level, len(y) + 1) * error
    return mean, (max(0.0, centre - half), min(1.0, centre + half))


def _powered(y: list[float], f: list[float], rest: list[float]) -> tuple[float, float]:
    """The estimate and its standard error from labels ``y``, the judge's scores ``f`` of the
    same tasks and its scores of the ``rest``. The weight is the slope of the labels on the
    judge's scores, reduced because the labelled tasks are part of the evaluation too."""
    n, weight, shift = len(y), 0.0, 0.0
    if rest and (spread := statistics.variance(f)):
        slope = statistics.covariance(y, f) / spread
        weight = min(1.0, max(0.0, slope / (1 + n / len(rest))))
        shift = statistics.fmean(rest) - statistics.fmean(f)
    error = statistics.variance([a - weight * b for a, b in zip(y, f, strict=True)]) / n
    if len(rest) > 1:
        error += weight**2 * statistics.variance(rest) / len(rest)
    return statistics.fmean(y) + weight * shift, sqrt(error)
