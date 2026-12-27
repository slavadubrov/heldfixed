import random

import pytest

from heldfixed import agreement, corrected_mean
from heldfixed.stats import wilson


def test_agreement_counts_false_accepts_and_false_rejects():
    pairs = [(True, True)] * 6 + [(True, False)] * 2 + [(False, False)] * 3 + [(False, True)]
    a = agreement(pairs)
    assert (a["n"], a["agree"], a["false_accepts"], a["false_rejects"]) == (12, 9, 2, 1)
    assert a["accuracy"] == 0.75 and a["accuracy_ci"] == wilson(9, 12)
    # A person failed five runs and passed seven.
    assert a["false_accept_rate"] == 2 / 5 and a["false_accept_rate_ci"] == wilson(2, 5)
    assert a["false_reject_rate"] == 1 / 7 and a["false_reject_rate_ci"] == wilson(1, 7)
    # Chance agreement: (8 * 7 + 4 * 5) / 144.
    assert a["kappa"] == pytest.approx((0.75 - 76 / 144) / (1 - 76 / 144))
    assert a["kappa_ci"][0] < a["kappa"] < a["kappa_ci"][1]


def test_few_labels_give_wide_intervals_even_without_a_mistake():
    a = agreement([(True, True)] * 10 + [(False, False)] * 2)
    assert a["accuracy"] == a["kappa"] == 1.0
    assert a["accuracy_ci"][0] < 0.8 and a["false_accept_rate_ci"][1] > 0.6
    # Every resample of pairs without a mistake agrees fully too, so it shows no width.
    assert agreement([(True, True)] * 5 + [(False, False)] * 5)["kappa_ci"] is None


def test_an_undecided_judge_accepts_nothing():
    a = agreement([(True, True), (None, True), (None, False), (False, False)])
    assert (a["agree"], a["false_accepts"], a["false_rejects"]) == (2, 0, 1)
    assert a["confusion"]["judge None, person True"] == 1
    with pytest.raises(ValueError, match="label"):
        agreement([(True, True), (True, None)])


def test_kappa_is_unknown_when_every_label_is_the_same():
    a = agreement([(True, True)] * 5)
    assert a["kappa"] is None and a["kappa_ci"] is None and a["false_accept_rate"] is None


def test_grades_other_than_pass_and_fail_have_no_false_accepts():
    a = agreement([("good", "good"), ("good", "poor"), ("poor", "poor")])
    assert a["agree"] == 2 and a["confusion"]["judge good, person poor"] == 1
    assert "false_accepts" not in a
    with pytest.raises(ValueError, match="no labelled"):
        agreement([])


# -- a judge's mean, corrected by labels ----------------------------------------------------


def scores(*counts):
    """(judge, person or None for no label, how many tasks) -> scores and labels."""
    judge, person = {}, {}
    for f, y, n in counts:
        for _ in range(n):
            t = f"t{len(judge)}"
            judge[t] = float(f)
            if y is not None:
                person[t] = float(y)
    return judge, person


def test_the_estimate_is_the_one_of_the_reference_implementation():
    # ppi-python 0.2.3 on the same data. It weighs the judge a little differently, so the
    # results agree to two decimals.
    judge, person = scores(
        (1, 1, 30), (1, 0, 3), (0, 1, 9), (0, 0, 18), (1, None, 81), (0, None, 59)
    )
    mean, (lo, hi) = corrected_mean(judge, person)
    assert mean == pytest.approx(0.66157, abs=2e-3)
    assert (lo, hi) == pytest.approx((0.55730, 0.76584), abs=0.02)


def test_a_judge_that_agrees_with_every_label_is_believed():
    judge, person = scores((1, 1, 20), (0, 0, 10), (1, None, 60), (0, None, 10))
    mean, (lo, hi) = corrected_mean(judge, person)
    assert mean == pytest.approx(0.8)  # its mean over all 100 tasks
    assert lo < 0.75 and hi > 0.85  # thirty labels do not prove it perfect


def test_the_estimate_is_a_possible_score():
    # The judge gives half points to the labelled tasks and full points to the others.
    judge = {f"t{i}": 0.5 if i < 4 else 1.0 for i in range(40)} | {"t0": 0.0}
    mean, (lo, hi) = corrected_mean(judge, {"t0": 0.0, "t1": 1.0, "t2": 1.0, "t3": 1.0})
    assert mean == 1.0 and 0 <= lo <= hi <= 1


def test_a_judge_that_passes_everything_is_ignored():
    judge, person = scores((1, 1, 12), (1, 0, 8), (1, None, 80))
    assert corrected_mean(judge, person)[0] == pytest.approx(0.6)


def test_a_lenient_judge_is_corrected_downwards():
    judge, person = scores((1, 1, 24), (1, 0, 8), (0, 0, 8), (1, None, 48), (0, None, 12))
    mean, (_, hi) = corrected_mean(judge, person)
    assert sum(judge.values()) / len(judge) == 0.8
    assert 0.55 < mean < 0.65 and hi < 0.8


def test_labels_for_every_task_need_no_judge():
    judge, person = scores((1, 1, 15), (0, 1, 5), (1, 0, 10))
    mean, (lo, hi) = corrected_mean(judge, person)
    assert mean == pytest.approx(2 / 3) and lo < mean < hi


def test_the_interval_keeps_its_promise_with_few_labels_and_high_success():
    # The published interval covers the true rate in 62% of such evaluations.
    covered = 0
    for seed in range(300):
        rng = random.Random(seed)
        truth = {f"t{i}": rng.random() < 0.95 for i in range(100)}
        judge = {t: float(rng.random() < (0.95 if ok else 0.1)) for t, ok in truth.items()}
        person = {t: float(truth[t]) for t in list(truth)[:20]}
        lo, hi = corrected_mean(judge, person)[1]
        covered += lo <= 0.95 <= hi
    assert covered >= 285


@pytest.mark.parametrize(
    "judge, person, message",
    [
        ({"a": 1.0, "b": 0.0}, {"a": 1.0, "c": 0.0}, "no score for c"),
        ({"a": 1.0, "b": 0.0}, {"a": 1.0}, "two labels"),
        ({"a": 4.0, "b": 0.0}, {"a": 1.0, "b": 0.0}, "from 0 to 1"),
    ],
)
def test_a_correction_refuses_data_it_cannot_use(judge, person, message):
    with pytest.raises(ValueError, match=message):
        corrected_mean(judge, person)
