import random
import statistics
from fractions import Fraction
from itertools import combinations, product
from math import isclose

import pytest

from heldfixed.stats import (
    bootstrap,
    fisher_loss,
    holm,
    mean_interval,
    mean_test,
    percentile,
    permutation_test,
    t_quantile,
    wilcoxon_test,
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


def test_wilcoxon_matches_hand_computed_values():
    assert wilcoxon_test([1.0] * 6) == 2 / 64 == 0.03125
    assert wilcoxon_test([1 / 3] * 5 + [0.0] * 20) == 0.0625
    assert wilcoxon_test([1.0] * 4) == 0.125
    # The loss has rank 1; only sums <= 1 or >= 27 are as far from the mean of 14.
    assert wilcoxon_test([1.0] * 6 + [-1 / 3]) == 4 / 128 == 0.03125
    assert wilcoxon_test([1.0] * 6 + [-1.0] * 2) == 0.2890625  # all tied: a sign test
    assert wilcoxon_test([-1.0] * 6 + [1 / 3]) == wilcoxon_test([1.0] * 6 + [-1 / 3])
    assert wilcoxon_test([0.0, 1e-13, -1e-13]) == wilcoxon_test([]) == 1.0
    assert wilcoxon_test([2 / 3 - 1 / 3, 1 / 3, -1 / 3]) == 1.0  # roundoff still ties


def test_wilcoxon_matches_every_sign_assignment():
    rng = random.Random(3)
    for _ in range(20):
        d = [rng.choice([-1, -2 / 3, -1 / 3, 0, 1 / 3, 2 / 3, 1]) for _ in range(rng.randint(1, 9))]
        nz = sorted((x for x in d if x), key=abs)
        rank = {
            a: statistics.fmean(i + 1 for i, x in enumerate(nz) if abs(x) == a)
            for a in map(abs, nz)
        }
        ranks = [rank[abs(x)] for x in nz]
        mean, obs = sum(ranks) / 2, sum(r for r, x in zip(ranks, nz, strict=True) if x > 0)
        sums = [
            sum(r for r, s in zip(ranks, signs, strict=True) if s)
            for signs in product([0, 1], repeat=len(nz))
        ]
        expected = (
            statistics.fmean(abs(w - mean) >= abs(obs - mean) - 1e-9 for w in sums) if nz else 1.0
        )
        assert isclose(wilcoxon_test(d), expected)


def test_wilcoxon_is_continuous_where_it_switches_to_the_normal_approximation():
    rng = random.Random(9)
    d = [rng.gauss(0.3, 1) for _ in range(51)]
    exact, approximate = wilcoxon_test(d[:50]), wilcoxon_test(d)
    assert 0 < approximate < 1 and abs(exact - approximate) < 0.05
    assert wilcoxon_test([1.0] * 2000) < 1e-12  # thousands of tasks stay fast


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


def test_the_fisher_loss_is_the_chance_that_noise_gives_so_few_passes():
    def p(base, cand, n):
        return fisher_loss(
            [True] * base + [False] * (n - base), [True] * cand + [False] * (n - cand)
        )

    assert p(3, 0, 3) == Fraction(1, 20)
    assert p(3, 1, 3) == p(2, 0, 3) == Fraction(1, 5)
    assert p(5, 0, 5) == Fraction(1, 252) and p(5, 1, 5) == p(4, 0, 5) == Fraction(1, 42)
    assert p(1, 3, 3) == 1


def test_holm_multiplies_by_the_hypotheses_left_and_never_decreases():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == [1.0, 1.0] and holm([]) == []


def test_wilson_gives_a_width_to_zero_events():
    assert wilson(0, 12) == pytest.approx((0.0, 0.2425), abs=1e-4)
    assert wilson(12, 12) == pytest.approx((0.7575, 1.0), abs=1e-4)
    assert wilson(0, 0) is None
