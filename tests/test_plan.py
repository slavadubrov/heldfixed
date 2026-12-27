import random
from itertools import product
from math import comb
from time import perf_counter

import pytest
from helpers import grades_for

from heldfixed import compare
from heldfixed.plan import disagreement, smallest_difference, smallest_margin, tasks_needed
from heldfixed.stats import mean_interval, sign_flip_test


def test_a_smaller_difference_needs_more_tasks():
    needed = [tasks_needed(d, trials=3) for d in (0.2, 0.1, 0.05)]
    assert needed == [46, 108, 277]


def test_more_runs_help_less_than_more_tasks():
    # Repeated runs lower only the noise between runs of one task.
    once, ten, endless = (smallest_difference(50, trials=k) for k in (1, 10, 10_000))
    assert once > ten > endless > 0.7 * ten
    assert smallest_difference(200, trials=1) < endless


def test_the_two_questions_have_the_same_answer():
    n = tasks_needed(0.1, trials=5)
    assert smallest_difference(n, trials=5) <= 0.1 < smallest_difference(n - 1, trials=5)


def test_a_plan_for_a_small_difference_is_quick():
    started = perf_counter()
    # The exact sums give 10300 tasks after 13 seconds.
    assert tasks_needed(0.02, trials=1, rerun=0.5) == pytest.approx(10300, rel=0.002)
    assert perf_counter() - started < 3


def adopted(n, gain, loss, level=0.95):
    """The chance that the success rule adopts, from every number of gained and lost tasks."""
    total = 0.0
    for up, down in product(range(n + 1), repeat=2):
        if (same := n - up - down) < 0:
            continue
        d = [1.0] * up + [-1.0] * down + [0.0] * same
        if mean_interval(d, level=level)[0] > 0 and sign_flip_test(d) <= 1 - level + 1e-12:
            ways = comb(n, up) * comb(n - up, down)
            total += ways * gain**up * loss**down * (1 - gain - loss) ** same
    return total


def test_a_plan_for_one_run_per_task_is_exact():
    # 60% of the tasks go from never to always passing. Two runs of one harness disagree on
    # 10% of tasks, which gains 5% more and loses 5%.
    n = tasks_needed(0.6, trials=1)
    assert adopted(n - 1, 0.65, 0.05) < 0.8 <= adopted(n, 0.65, 0.05)
    assert tasks_needed(0.6, trials=1, power=0.95) > n


@pytest.mark.parametrize(
    "difference, trials, level", [(0.1, 3, 0.95), (0.2, 1, 0.95), (0.7, 3, 0.95), (0.9, 3, 0.99)]
)
def test_the_planned_power_is_the_power_of_compare(difference, trials, level):
    # The case the default assumes: the gained tasks go from never to always passing, and
    # two runs of one harness disagree on 10% of tasks.
    n = tasks_needed(difference, trials, level=level)
    hits, rng = 0, random.Random(5)
    for _ in range(400):
        d = []
        for _ in range(n):
            gained = rng.random() < difference
            p = rng.choice([0.947, 0.053])  # 2p(1 - p) = 0.1
            passes = [sum(rng.random() < p for _ in range(trials)) / trials for _ in range(2)]
            d.append(1.0 if gained else passes[1] - passes[0])
        hits += mean_interval(d, level=level)[0] > 0 and sign_flip_test(d) <= 1 - level + 1e-12
    assert hits / 400 > 0.77  # planned: 0.80 or more


def test_a_pilot_can_only_raise_the_number_of_tasks():
    usual = tasks_needed(0.1, trials=5)
    # Two harnesses that behave alike say nothing about a change that gains a tenth.
    assert tasks_needed(0.1, trials=5, between=0.1) == usual
    # These two gain some tasks and lose others.
    assert tasks_needed(0.1, trials=5, between=0.4) > 2 * usual


def test_a_plan_never_goes_below_the_tasks_that_compare_needs():
    assert tasks_needed(1.0, trials=100) == 6
    assert tasks_needed(1.0, trials=100, level=0.99) == 8  # 2 / 2**8 is the first p below 0.01
    with pytest.raises(ValueError, match="6 tasks"):
        smallest_difference(5, trials=3)
    with pytest.raises(ValueError, match="7 tasks cannot show"):
        smallest_difference(7, trials=3, level=0.99)


@pytest.mark.parametrize(
    "bad",
    [
        {"difference": 0.001},
        {"difference": 1.5},
        {"trials": 0},
        {"rerun": 1.2},
        {"power": 0.0},
        {"power": 0.9999},
        {"level": 95},
    ],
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
    # A task that only one of them ran does not count, and one run per task shows nothing.
    _, more = grades_for({"x": [False, False], "y": [True, True], "z": [False]}, "b")
    assert disagreement(a, more) == disagreement(a, b)
    assert disagreement(grades_for({"x": [True], "y": [True]})[1]) is None
