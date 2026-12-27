import random

import pytest
from helpers import grades_for

from heldfixed import compare
from heldfixed.plan import disagreement, smallest_difference, smallest_margin, tasks_needed
from heldfixed.stats import mean_interval, sign_flip_test


def test_a_smaller_difference_needs_more_tasks():
    needed = [tasks_needed(d, trials=3) for d in (0.2, 0.1, 0.05)]
    assert needed == [40, 99, 256]


def test_more_runs_help_less_than_more_tasks():
    # Repeated runs lower only the noise between runs of one task.
    once, ten, endless = (smallest_difference(50, trials=k) for k in (1, 10, 10_000))
    assert once > ten > endless > 0.7 * ten
    assert smallest_difference(200, trials=1) < endless


def test_the_two_questions_have_the_same_answer():
    n = tasks_needed(0.1, trials=5)
    assert smallest_difference(n, trials=5) <= 0.1 < smallest_difference(n - 1, trials=5)


def test_known_cases():
    # A pilot gives how often runs disagree: the variance of one task's difference is
    # 0.15 - 0.10 - 0.1^2 between harnesses and 0.10 / 5 between runs, 0.06 in all. Normal
    # quantiles need (1.960 + 0.842)^2 * 0.06 / 0.1^2 = 47 tasks and Student's t adds two.
    assert tasks_needed(0.1, trials=5, rerun=0.10, between=0.15) == 49
    # Without one, a tenth of the tasks goes from never to always passing: 0.09 + 0.02.
    assert tasks_needed(0.1, trials=5) == 89


@pytest.mark.parametrize("difference, trials", [(0.1, 3), (0.2, 1)])
def test_the_planned_power_is_the_power_of_compare(difference, trials):
    # The case the default assumes: the gained tasks go from never to always passing, and
    # two runs of one harness disagree on 10% of tasks.
    n = tasks_needed(difference, trials)
    adopted, rng = 0, random.Random(5)
    for _ in range(400):
        base, cand = {}, {}
        for i in range(n):
            gained = rng.random() < difference
            # p(1 - p) = 0.05 / (1 - difference) on the other tasks.
            p = 0.5 - (0.25 - 0.05 / (1 - difference)) ** 0.5
            p = 1 - p if rng.random() < 0.5 else p
            base[i] = sum(rng.random() < (0 if gained else p) for _ in range(trials)) / trials
            cand[i] = sum(rng.random() < (1 if gained else p) for _ in range(trials)) / trials
        d = [cand[i] - base[i] for i in range(n)]
        interval = mean_interval(d)
        adopted += interval[0] > 0 and sign_flip_test(d) <= 0.05
    # Planned: 0.80. The sign-flip test costs a few points when each task runs once.
    assert 0.70 < adopted / 400 < 0.88


def test_a_plan_never_goes_below_the_tasks_that_compare_needs():
    assert tasks_needed(0.9, trials=100) == 6
    with pytest.raises(ValueError, match="6 tasks"):
        smallest_difference(5, trials=3)


@pytest.mark.parametrize(
    "bad", [{"difference": 0}, {"difference": 1.5}, {"trials": 0}, {"rerun": 1.2}, {"power": 1.0}]
)
def test_a_plan_refuses_impossible_numbers(bad):
    with pytest.raises(ValueError):
        tasks_needed(**{"difference": 0.1, "trials": 3, **bad})


def test_the_smallest_margin_is_the_one_compare_uses():
    pattern = {f"t{i}": [True] * 3 for i in range(40)}
    margin = smallest_margin(40)
    for m, decision in ((margin + 1e-6, "adopt"), (margin - 1e-6, "inconclusive")):
        uc, base = grades_for(pattern, "base", cost=0.01, margin=m)
        assert compare(uc, base, grades_for(pattern, "cand")[1]).decision == decision


def test_disagreement_counts_pairs_of_runs_that_end_differently():
    _, a = grades_for({"x": [True, True, False], "y": [True, True, True]}, "a")
    _, b = grades_for({"x": [False, False], "y": [True, True]}, "b")
    assert disagreement(a) == pytest.approx((2 / 3 + 0) / 2)
    assert disagreement(a, b) == pytest.approx((2 / 3 + 0) / 2)
    _, once = grades_for({"x": [True], "y": [True]})
    with pytest.raises(ValueError, match="two runs"):
        disagreement(once)
