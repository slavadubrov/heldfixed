"""Intervals and tests on plain numbers. Nothing here knows about tasks or harnesses.

Each function follows a published method, named in its docstring. DESIGN.md says why each
one is here, and docs/decisions.md shows how often each one is wrong on simulated runs.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence
from fractions import Fraction
from functools import lru_cache
from math import atan, ceil, comb, cos, erfc, isfinite, pi, sin, sqrt
from statistics import NormalDist

Interval = tuple[float, float]
ZERO = 1e-12  # a difference smaller than this is roundoff and counts as no change
EXACT = 50  # the most changed tasks for which wilcoxon_test counts every sign assignment


def _t_inside(t: float, df: int) -> float:
    """P(|T| <= t) for Student's t with ``df`` degrees of freedom: the finite series of
    Abramowitz and Stegun, Handbook of Mathematical Functions, 26.7.3 and 26.7.4."""
    angle, odd = atan(t / sqrt(df)), df % 2
    square = cos(angle) ** 2
    term, total = cos(angle) if odd else 1.0, 0.0
    for m in range(odd, df - 1, 2):
        if m > odd:
            term *= (m - 1) / m * square
        total += term
    area = sin(angle) * total
    return (angle + area) * 2 / pi if odd else area


@lru_cache(maxsize=256)
def t_quantile(level: float, df: int) -> float:
    """The t for which P(|T| <= t) is ``level``: 2.0 for a 95% interval and 60 degrees."""
    lo, hi = 0.0, 1.0
    while _t_inside(hi, df) < level:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _t_inside(mid, df) < level else (lo, mid)
    return hi


def _mean(
    values: Sequence[float], clusters: Sequence[Hashable] | None, bounds: Interval | None
) -> tuple[float, float, int]:
    """The mean, its standard error and the degrees of freedom."""
    groups: dict[Hashable, list[float]] = defaultdict(list)
    for i, x in enumerate(values):
        groups[clusters[i] if clusters else i].append(x)
    sums = [(sum(g), float(len(g))) for g in groups.values()]
    if bounds and sums:
        weight = len(values) / len(sums)  # one more cluster of the average size at each end
        sums += [(weight * b, weight) for b in bounds]
    n, g = sum(w for _, w in sums), len(sums)
    if g < 2:
        return (sums[0][0] / n if sums else 0.0), float("inf"), 0
    mean = sum(s for s, _ in sums) / n
    spread = g / (g - 1) * sum((s - w * mean) ** 2 for s, w in sums)
    return mean, sqrt(spread) / n, g - 1


def mean_interval(
    values: Sequence[float],
    *,
    level: float = 0.95,
    clusters: Sequence[Hashable] | None = None,
    bounds: Interval | None = None,
) -> Interval | None:
    """Student's t interval of the mean; None for a single value.

    ``clusters`` names the group of each value. Values of one group are not independent, so
    the standard error is computed over groups (the CR1 cluster-robust estimator; Miller,
    arXiv 2411.00640, applies it to model evaluations).

    ``bounds`` are the lowest and the highest possible value. One imaginary value is then
    added at each of them, the idea Agresti and Coull (1998) used for a proportion. Without
    it, 32 tasks that all pass give the interval 1 to 1, as if nothing could ever fail."""
    mean, error, df = _mean(values, clusters, bounds)
    if not df:
        return None
    half = t_quantile(level, df) * error
    if bounds:
        return max(bounds[0], mean - half), min(bounds[1], mean + half)
    return mean - half, mean + half


def mean_test(values: Sequence[float], clusters: Sequence[Hashable] | None = None) -> float:
    """The two-sided p-value of the t-test that the mean is zero."""
    mean, error, df = _mean(values, clusters, None)
    if not df or abs(mean) < ZERO:
        return 1.0
    return max(0.0, 1 - _t_inside(abs(mean) / error, df)) if error > ZERO else 0.0


def bootstrap[T](
    units: Sequence[T],
    statistic: Callable[[list[T]], float | None],
    *,
    n: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> Interval | None:
    """The expanded percentile interval of ``statistic`` over ``n`` resamples of the units.

    The plain percentile interval is too narrow with few units. This one widens the
    percentiles until the interval of a mean matches Student's t (Hesterberg, The American
    Statistician 69(4), 2015). A resample on which the statistic cannot be computed is
    undefined; when more of them are undefined than one tail holds, the interval is None."""
    m = len(units)
    if m < 2:
        return None
    tail = NormalDist().cdf(-sqrt(m / (m - 1)) * t_quantile(level, m - 1))
    rng = random.Random(seed)
    known = []
    for _ in range(n):
        try:
            value = statistic(rng.choices(units, k=m))
        except (ArithmeticError, ValueError):
            continue
        if value is not None and isfinite(value):
            known.append(value)
    if not known or n - len(known) > tail * n:
        return None
    known.sort()
    return known[int(tail * len(known))], known[min(len(known) - 1, int((1 - tail) * len(known)))]


def percentile(values: Sequence[float], p: float) -> float | None:
    """The nearest-rank percentile; None for no values."""
    if not 0 <= p <= 100:
        raise ValueError(f"a percentile is between 0 and 100, not {p}")
    if not values:
        return None
    return sorted(values)[max(0, ceil(Fraction(str(p)) * len(values) / 100) - 1)]


def signed_ranks(diffs: Sequence[float]) -> tuple[int, int, float]:
    """Twice the positive and twice the negative rank sum of the Wilcoxon signed-rank test,
    and its two-sided p-value. Zero differences are dropped and ties share a rank. The
    p-value is exact for up to EXACT changed tasks and a normal approximation above."""
    d = sorted((x for x in diffs if abs(x) >= ZERO), key=abs)
    ranks = [0] * len(d)  # doubled average ranks, so ties stay integers
    i = 0
    while i < len(d):
        j = i
        while j + 1 < len(d) and abs(d[j + 1]) - abs(d[i]) < ZERO:
            j += 1
        ranks[i : j + 1] = [i + j + 2] * (j + 1 - i)
        i = j + 1
    total = sum(ranks)
    pos = sum(r for r, x in zip(ranks, d, strict=True) if x > 0)
    far = abs(2 * pos - total)
    if not d:
        return 0, 0, 1.0
    if len(d) > EXACT:
        return pos, total - pos, erfc(far / sqrt(2 * sum(r * r for r in ranks)))
    counts = [1] + [0] * total  # counts[w]: sign assignments whose positive sum is w
    for r in ranks:
        for w in range(total, r - 1, -1):
            counts[w] += counts[w - r]
    extreme = sum(c for w, c in enumerate(counts) if abs(2 * w - total) >= far)
    return pos, total - pos, extreme / 2 ** len(d)


def wilcoxon_test(diffs: Sequence[float]) -> float:
    """The two-sided p-value of the Wilcoxon signed-rank test on paired differences: how
    often random signs put the rank sum at least as far from its mean."""
    return signed_ranks(diffs)[2]


def permutation_test(
    base_runs: Sequence[Sequence[bool]], candidate_runs: Sequence[Sequence[bool]]
) -> float:
    """The exact one-sided p-value of a permutation test over runs, stratified by task.

    ``base_runs[i]`` and ``candidate_runs[i]`` hold the pass results of task i's runs. If
    the change does nothing, the two labels can be swapped between the runs of one task.
    The candidate's passes in a task then follow the hypergeometric distribution. The
    p-value is the chance that swapping leaves the candidate at least as many passes."""
    counts, total, seen = [1], 1, 0
    for b, c in zip(base_runs, candidate_runs, strict=True):
        nb, nc = len(b), len(c)
        if not nb or not nc:
            raise ValueError("every task needs at least one run of each harness")
        k = sum(map(bool, b)) + sum(map(bool, c))
        if k in (0, nb + nc):  # every relabelling gives the same count
            continue
        seen += sum(map(bool, c))
        ways = [comb(k, x) * comb(nb + nc - k, nc - x) for x in range(nc + 1)]
        new = [0] * (len(counts) + nc)
        for i, a in enumerate(counts):
            for x, w in enumerate(ways):
                new[i + x] += a * w
        counts, total = new, total * comb(nb + nc, nc)
    return sum(counts[seen:]) / total


def fisher_loss(base: Sequence[bool], candidate: Sequence[bool]) -> Fraction:
    """The one-sided Fisher exact p-value that one task's candidate runs pass less often:
    the chance that the task's passes, dealt at random between the two harnesses, leave the
    candidate this few or fewer."""
    nb, nc = len(base), len(candidate)
    if not nb or not nc:
        raise ValueError("every task needs at least one run of each harness")
    c = sum(map(bool, candidate))
    k = sum(map(bool, base)) + c
    low = sum(comb(k, x) * comb(nb + nc - k, nc - x) for x in range(c + 1))
    return Fraction(low, comb(nb + nc, nc))


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down adjustment (1979). Rejecting the values at or below 0.05 keeps the
    chance of even one false rejection in the whole family at 5%."""
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    out, worst = [0.0] * len(p_values), 0.0
    for left, i in zip(range(len(order), 0, -1), order, strict=True):
        worst = max(worst, min(1.0, left * p_values[i]))
        out[i] = worst
    return out


def wilson(passes: int, n: int, level: float = 0.95) -> Interval | None:
    """Wilson's score interval (1927) for a share of independent trials; None without any."""
    if not n:
        return None
    z = NormalDist().inv_cdf((1 + level) / 2)
    share, scale = passes / n, 1 + z * z / n
    middle = (share + z * z / (2 * n)) / scale
    half = z * sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / scale
    return max(0.0, middle - half), min(1.0, middle + half)
