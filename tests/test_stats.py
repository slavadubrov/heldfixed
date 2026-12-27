import random
import statistics
from fractions import Fraction
from itertools import combinations, product
from math import isclose

import pytest

from heldfixed.stats import (
    bootstrap,
    holm,
    mean_interval,
    mean_test,
    percentile,
    permutation_test,
    sign_flip_test,
    t_quantile,
    wilson,
)

ZERO3, ALL3 = [False] * 3, [True] * 3


@pytest.mark.parametrize(
    "df, expected",
    [(1, 12.7062), (2, 4.30265), (5, 2.57058), (9, 2.26216), (30, 2.04227), (1000, 1.96234)],
)
def test_t_quantiles_match_the_printed_table(df, expected):
    assert t_quantile(0.95, df) == pytest.approx(expected, rel=1e-5)


def test_the_mean_interval_is_the_students_t_interval():
    # mean 3, standard error 0.70711, t(4) = 2.77645
    assert mean_interval([1, 2, 3, 4, 5]) == pytest.approx((1.03676, 4.96324), abs=1e-5)
    assert mean_interval([7.0]) is None  # one value says nothing about the spread


def test_clusters_that_move_together_count_as_one_observation_each():
    alone = mean_interval([1, 1, 0, 0])
    paired = mean_interval([1, 1, 0, 0], clusters=["a", "a", "b", "b"])
    assert alone == pytest.approx((0.5 - 0.91869, 0.5 + 0.91869), abs=1e-4)
    assert paired == pytest.approx((0.5 - 6.3531, 0.5 + 6.3531), abs=1e-3)  # t(1) = 12.706
    # Clusters of one task change nothing.
    assert mean_interval([1, 1, 0, 0], clusters=list("abcd")) == pytest.approx(alone)


def test_bounds_add_one_best_and_one_worst_value_so_equal_results_keep_a_width():
    lo, hi = mean_interval([1.0] * 32, bounds=(0, 1))
    assert (lo, hi) == (pytest.approx(0.9107, abs=1e-3), 1.0)
    assert mean_interval([1.0] * 32) == (1.0, 1.0)
    # No task changed, and a loss is still possible: about 2.8 / n.
    assert mean_interval([0.0] * 150, bounds=(-1, 1))[0] == pytest.approx(-0.0185, abs=1e-3)
    assert mean_interval([1.0], bounds=(0, 1)) == (0.0, 1.0)
    # 32 tasks in 4 equal clusters are 4 observations, so the bound is far wider.
    assert mean_interval([1.0] * 32, bounds=(0, 1), clusters=[i % 4 for i in range(32)])[0] < 0.5


def test_the_mean_test_agrees_with_the_interval_on_where_zero_lies():
    rng = random.Random(1)
    for _ in range(50):
        d = [rng.gauss(0.4, 1) for _ in range(rng.randint(3, 20))]
        lo, hi = mean_interval(d)
        assert (mean_test(d) <= 0.05) == (lo >= 0 or hi <= 0)
    assert mean_test([0.0] * 5) == 1.0 and mean_test([0.5] * 5) == 0.0
    assert mean_test([1.0]) == 1.0


def test_the_bootstrap_resamples_units_and_is_unknown_when_a_tail_is_undefined():
    lo, hi = bootstrap([1.0, 2.0, 3.0, 4.0, 5.0], statistics.fmean)
    assert 1.0 <= lo < 3.0 < hi <= 5.0
    assert bootstrap([2.0] * 4, statistics.fmean) == (2.0, 2.0)
    assert bootstrap([1.0], statistics.fmean) is None

    def needs_a_one(drawn):
        return statistics.fmean([x for x in drawn if x == 1.0])  # raises without a 1

    assert bootstrap([1.0, 0.0, 0.0], needs_a_one) is None


def test_the_bootstrap_of_a_mean_is_about_as_wide_as_the_t_interval():
    rng = random.Random(4)
    x = [rng.gauss(0, 1) for _ in range(8)]
    (a, b), (c, d) = bootstrap(x, statistics.fmean), mean_interval(x)
    assert 0.8 < (b - a) / (d - c) < 1.2


def test_percentiles_are_nearest_rank_without_roundoff():
    values = list(range(1, 101))
    assert [percentile(values, p) for p in (0, 14, 50, 95, 100)] == [1, 14, 50, 95, 100]
    assert percentile(list(range(1, 751)), 4.4) == 33
    assert percentile([], 50) is None
    for p in (-1, 101, float("nan")):
        with pytest.raises(ValueError, match="between"):
            percentile(values, p)


def test_sign_flips_match_hand_computed_values():
    assert sign_flip_test([1.0] * 6) == 2 / 64 == 0.03125
    assert sign_flip_test([1 / 3] * 5 + [0.0] * 20) == 0.0625
    assert sign_flip_test([1.0] * 4) == 0.125
    # The small loss may take either sign, so only the six large gains count: 4 of 128.
    assert sign_flip_test([1.0] * 6 + [-1 / 3]) == 4 / 128
    assert sign_flip_test([1.0] * 6 + [-1.0] * 2) == 0.2890625
    assert sign_flip_test([-1.0] * 6 + [1 / 3]) == sign_flip_test([1.0] * 6 + [-1 / 3])
    assert sign_flip_test([0.0, 1e-13, -1e-13]) == sign_flip_test([]) == 1.0
    assert sign_flip_test([2 / 3 - 1 / 3, 1 / 3, -1 / 3]) == 1.0  # roundoff still ties


def test_sign_flips_match_every_sign_assignment():
    rng = random.Random(3)
    for _ in range(30):
        d = [rng.choice([-1, -2 / 3, -0.4, 0, 0.1, 1 / 3, 1]) for _ in range(rng.randint(1, 9))]
        sums = [
            abs(sum(s * x for s, x in zip(signs, d, strict=True)))
            for signs in product([-1, 1], repeat=len(d))
        ]
        expected = statistics.fmean(x >= abs(sum(d)) - 1e-9 for x in sums)
        assert isclose(sign_flip_test(d), expected)


def test_the_size_of_a_change_counts_in_a_sign_flip():
    # Eight tasks go from never to always passing; the noise of ten runs moves sixty more.
    noise = [0.1, -0.1] * 30
    assert sign_flip_test([1.0] * 8 + noise) < 0.02
    assert sign_flip_test(noise) == 1.0


def test_sign_flips_are_continuous_where_the_normal_approximation_starts(monkeypatch):
    rng = random.Random(9)
    d = [round(rng.gauss(0.1, 1), 2) for _ in range(150)]
    exact = sign_flip_test(d)
    monkeypatch.setattr("heldfixed.stats.EXACT_BITS", 0)
    assert 0.01 < exact < 0.99 and abs(sign_flip_test(d) - exact) < 0.005
    monkeypatch.undo()
    assert sign_flip_test([0.1, -0.1, 1.0] * 1000) < 1e-12  # thousands of tasks stay fast


def test_the_run_permutation_test_matches_hand_computed_values():
    # One task: 3 passed runs of 6 fall on the candidate's 3 in 1 of C(6, 3) = 20 ways.
    assert permutation_test([ZERO3], [ALL3]) == 1 / 20
    assert permutation_test([ZERO3] * 4, [ALL3] * 4) == 1 / 20**4
    # 5 passed runs of 6: the candidate has all 3 in 10 of 20 ways.
    assert permutation_test([[True, True, False]], [ALL3]) == 0.5
    # Tasks that pass or fail every run on both sides add nothing.
    assert permutation_test([ZERO3] * 4 + [ALL3] * 9, [ALL3] * 13) == 1 / 20**4
    assert permutation_test([ZERO3, ALL3], [ZERO3, ALL3]) == 1.0
    assert permutation_test([ALL3], [ZERO3]) == 1.0  # one-sided: a loss is not a gain
    with pytest.raises(ValueError, match="at least one run"):
        permutation_test([[]], [ALL3])


def test_the_run_permutation_test_matches_every_relabelling():
    rng = random.Random(5)
    for _ in range(30):
        tasks = rng.randint(1, 3)
        base = [[rng.random() < 0.5 for _ in range(rng.randint(1, 3))] for _ in range(tasks)]
        cand = [[rng.random() < 0.6 for _ in range(rng.randint(1, 4))] for _ in range(tasks)]
        pooled = [b + c for b, c in zip(base, cand, strict=True)]
        choices = [combinations(range(len(p)), len(c)) for p, c in zip(pooled, cand, strict=True)]
        totals = [
            sum(sum(p[i] for i in pick) for p, pick in zip(pooled, picks, strict=True))
            for picks in product(*choices)
        ]
        obs = sum(sum(c) for c in cand)
        expected = Fraction(sum(t >= obs for t in totals), len(totals))
        assert isclose(permutation_test(base, cand), expected)


def test_the_sign_flip_test_takes_many_uneven_differences():
    # 100 clusters of 8 tasks with 14 to 20 runs: the common denominator has 40 digits.
    rng = random.Random(1)
    share = lambda n: rng.randint(0, n) / n  # noqa: E731
    d = [
        sum(share(rng.randint(14, 20)) - share(rng.randint(14, 20)) for _ in range(8))
        for _ in range(100)
    ]
    assert sign_flip_test(d) == pytest.approx(mean_test(d), abs=0.02)
    assert sign_flip_test([x + 2 for x in d]) < 0.001


def test_on_one_task_the_permutation_test_is_fishers_exact_test():
    def p(base, cand, n):
        """The chance that the base passes so much more often than the candidate."""
        base, cand = ([True] * x + [False] * (n - x) for x in (base, cand))
        return permutation_test([cand], [base])

    assert p(3, 0, 3) == 1 / 20
    assert p(3, 1, 3) == p(2, 0, 3) == 1 / 5
    assert p(5, 0, 5) == 1 / 252 and p(5, 1, 5) == p(4, 0, 5) == 1 / 42
    assert p(1, 3, 3) == 1


def test_holm_multiplies_by_the_hypotheses_left_and_never_decreases():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == [1.0, 1.0] and holm([]) == []


def test_wilson_gives_a_width_to_zero_events():
    assert wilson(0, 12) == pytest.approx((0.0, 0.2425), abs=1e-4)
    assert wilson(12, 12) == pytest.approx((0.7575, 1.0), abs=1e-4)
    assert wilson(0, 0) is None
