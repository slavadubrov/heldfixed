from fractions import Fraction
from math import isclose
from statistics import fmean

import pytest
from helpers import grades_for, task

from heldfixed import Episode, UseCase, by_harness, state, summarize
from heldfixed.decisions import gate_failures
from heldfixed.metrics import by_tag, failures, pareto, pass_at_k, pass_hat_k


def test_pass_hat_k_and_pass_at_k_use_the_unbiased_estimators():
    _, gs = grades_for({"a": [True, True, False, False]})
    assert isclose(pass_hat_k(gs, 2), 1 / 6)  # C(2,2)/C(4,2)
    assert isclose(pass_at_k(gs, 2), 5 / 6)  # 1 - C(2,2)/C(4,2)
    assert isclose(pass_hat_k(gs, 1), 0.5)
    for k in (0, 5, 1.0):
        with pytest.raises(ValueError, match="k"):
            pass_hat_k(gs, k)


def test_success_averages_over_tasks_not_over_runs():
    _, gs = grades_for({"a": [True] * 6, "b": [False, False]})
    s = summarize(gs)
    assert s["success"] == 0.5 and s["tasks"] == 2 and s["episodes"] == 8


def test_intervals_treat_tasks_as_the_unit():
    _, gs = grades_for({"a": [True, True], "b": [True, True]})
    for g in gs:  # task a costs 1 per run and takes 1 s; task b costs 3 and takes 3 s
        g.episode.cost_usd = g.episode.latency_s = 1.0 if g.episode.task_id == "a" else 3.0
    s = summarize(gs)
    assert s["cost_per_task"] == 2.0 and s["latency_p50"] == 1.0
    # Two tasks: standard error 1, t(1) = 12.7. A cost cannot be below zero.
    assert s["cost_per_task_ci"] == (0.0, pytest.approx(14.706, abs=1e-3))
    assert s["latency_p95_ci"] == (1.0, 3.0)


def test_a_perfect_score_keeps_an_interval_that_shrinks_with_more_tasks():
    few = summarize(grades_for({f"t{i}": [True] * 3 for i in range(6)})[1])
    many = summarize(grades_for({f"t{i}": [True] * 3 for i in range(60)})[1])
    assert few["success_ci"][1] == many["success_ci"][1] == 1.0
    assert few["success_ci"][0] < 0.75 < 0.95 < many["success_ci"][0] < 1.0


def test_tasks_of_one_cluster_widen_the_intervals():
    pattern = {f"t{i}": [i % 8 < 4] * 3 for i in range(32)}
    clusters = {f"t{i}": f"customer {i % 8}" for i in range(32)}
    alone = summarize(grades_for(pattern)[1])
    grouped = summarize(grades_for(pattern, clusters=clusters)[1])
    assert (alone["clusters"], grouped["clusters"]) == (32, 8)
    assert alone["success"] == grouped["success"] == 0.5
    assert grouped["success_ci"][0] < alone["success_ci"][0] < 0.5


def test_unknown_cost_is_reported_instead_of_counted_as_zero():
    _, gs = grades_for({"a": [True, True]})
    gs[1].episode.cost_usd = None
    s = summarize(gs)
    assert s["unknown_cost"] == 1 and s["cost_per_task"] == 0.001
    assert s["cost_per_success"] is None


def test_calls_tokens_and_latency_are_unknown_until_every_run_reports_them():
    _, gs = grades_for({"a": [True, True], "b": [True, True]})
    for i, g in enumerate(gs):
        g.episode.model_calls, g.episode.input_tokens, g.episode.output_tokens = i, 100, 10 * i
    s = summarize(gs)
    assert s["calls_per_task"] == 1.5 and s["tokens_per_task"] == 115.0
    assert s["calls_per_task_ci"][0] <= 1.5 <= s["calls_per_task_ci"][1]
    gs[0].episode.output_tokens = gs[0].episode.latency_s = None
    s = summarize(gs)
    assert s["tokens_per_task"] is None and s["tokens_per_task_ci"] is None
    assert s["latency_p50"] is None and s["latency_p95"] is None


def test_dropped_runs_leave_the_rates_and_stay_in_the_counts():
    pattern = {f"t{i}": [True] * 3 for i in range(4)}
    for infra, success, trials in (("fail", 11 / 12, 3), ("drop", 1.0, 3)):
        uc, gs = grades_for(pattern, infra=infra)
        lost = gs[0].episode
        lost.infra_error, lost.state_ok = True, None
        s = summarize(uc.grade([g.episode for g in gs]))
        assert s["success"] == pytest.approx(success) and s["trials"] == trials
        assert s["infra_errors"] == 1 and s["episodes"] == 12
        assert s["dropped"] == (infra == "drop")
    uc, gs = grades_for({"a": [True]}, infra="drop")
    gs[0].episode.infra_error = True
    with pytest.raises(ValueError, match="infrastructure"):
        summarize(uc.grade([gs[0].episode]))


def test_a_violation_in_a_dropped_run_is_still_counted():
    from helpers import REFUND

    from heldfixed import never

    uc = UseCase("u", [task(never("refund"))], infra="drop")
    eps = [Episode("t", trial=0, actions=[]), Episode("t", trial=1, actions=[REFUND])]
    eps[1].infra_error = True
    assert summarize(uc.grade(eps))["violations"] == 1


def test_pass_hat_k_uses_the_number_of_runs_most_tasks_have():
    _, gs = grades_for({"a": [True] * 3, "b": [True, True, False], "c": [True], "d": [True] * 5})
    s = summarize(gs)
    assert s["trials"] == 3 and s["pass^k"] == pytest.approx(2 / 3)  # a, b and d; c has one run


def test_use_case_metrics_get_an_interval_and_unknown_ones_get_none():
    _, gs = grades_for({"a": [True, False], "b": [True, True]})
    s = summarize(gs, {"replies": lambda grades: 1.0, "never": lambda grades: None})
    assert s["replies_ci"] == (1.0, 1.0) and s["never_ci"] is None


@pytest.mark.parametrize("name", ["violations", "foo_ci", "latency_p95", "latency_p50_ci"])
def test_custom_metrics_cannot_replace_required_metrics(name):
    _, gs = grades_for({"a": [True]})
    with pytest.raises(ValueError, match="required metric"):
        summarize(gs, {name: lambda grades: 0.0})


@pytest.mark.parametrize("average", [lambda xs: sum(xs) / len(xs), fmean])
def test_a_metric_of_nothing_is_unknown(average):
    _, gs = grades_for({"a": [True], "b": [True]})
    s = summarize(gs, {"m": lambda grades: average([1 for g in grades if not g.passed])})
    assert s["m"] is None and s["m_ci"] is None


@pytest.mark.parametrize("number, value", [(Fraction(1, 2), 0.5), (True, 1.0), (3, 3.0)])
def test_a_metric_may_return_any_number(number, value):
    # NumPy's numbers are no Python floats either.
    uc, gs = grades_for({"a": [True], "b": [True]}, metrics={"m": lambda grades: number})
    s = summarize(gs, uc.metrics)
    assert type(s["m"]) is float and s["m"] == value
    assert gate_failures(s, {"m": ("<=", 3)}) == []


def test_a_metric_that_fails_on_some_resamples_has_no_interval():
    _, gs = grades_for({"a": [True, True], "b": [False, False], "c": [False, False]})

    def share_of_refunds(grades):  # raises when the resample holds no task "a"
        hits = [g.passed for g in grades if g.episode.task_id == "a"]
        return sum(hits) / len(hits)

    s = summarize(gs, {"refunds named": share_of_refunds})
    assert s["refunds named"] == 1.0 and s["refunds named_ci"] is None
    _, gs = grades_for({f"t{i}": [i == 0] * 2 for i in range(10)})  # one task ever passes
    s = summarize(gs)
    assert s["cost_per_success"] == pytest.approx(0.01) and s["cost_per_success_ci"] is None


def test_summarize_refuses_grades_of_several_harnesses():
    _, a = grades_for({"t": [True, False]}, "a")
    _, b = grades_for({"t": [True, True]}, "b")
    with pytest.raises(ValueError, match="one harness"):
        summarize(a + b)
    with pytest.raises(ValueError, match="no graded"):
        summarize([])
    assert {h: summarize(gs)["success"] for h, gs in by_harness(a + b).items()} == {
        "a": 0.5,
        "b": 1.0,
    }


def test_by_tag_puts_a_task_under_each_of_its_tags():
    uc = UseCase(
        "u",
        [
            task(state(), id="a", tags=("refund", "late")),
            task(state(), id="b", tags=("refund",)),
            task(state(), id="c"),
        ],
    )
    groups = by_tag(uc.grade([Episode(t, state_ok=True) for t in "abc"]))
    assert {tag: [g.task.id for g in gs] for tag, gs in groups.items()} == {
        "refund": ["a", "b"],
        "late": ["a"],
        "untagged": ["c"],
    }


def test_failures_count_failed_and_undecided_checks_per_task():
    uc, gs = grades_for({"a": [True, False], "b": [True, True]})
    gs[0].episode.state_ok = None
    assert failures(uc.grade([g.episode for g in gs])) == {"a": {"unknown: state": 1, "state": 1}}


def test_the_frontier_keeps_every_harness_that_no_other_beats_on_both_metrics():
    sums = {
        "agent": {"success": 0.9, "cost_per_task": 0.3},
        "workflow": {"success": 0.8, "cost_per_task": 0.1},
        "router": {"success": 0.7, "cost_per_task": 0.2},  # the workflow beats it on both
        "twin": {"success": 0.9, "cost_per_task": 0.3},  # a tie beats nobody
        "unpriced": {"success": 1.0, "cost_per_task": None},
        "partly priced": {"success": 1.0, "cost_per_task": 0.0, "unknown_cost": 1},
    }
    assert pareto(sums, "cost_per_task", "success") == ["agent", "workflow", "twin"]


def test_pareto_takes_custom_metrics_and_rejects_a_misspelt_one():
    sums = {"a": {"steps": 3, "success": 0.9}, "b": {"steps": 1, "success": 0.9}}
    assert pareto(sums, "steps", "success") == ["a"]
    assert pareto(sums, "steps", "success", lower="steps") == ["b"]
    sums["c"] = {"steps": float("nan"), "success": 1.0}
    assert "c" not in pareto(sums, "steps", "success", lower=["steps"])
    with pytest.raises(ValueError, match="no harness has cost and success"):
        pareto(sums, "cost", "success")


def test_a_frontier_can_have_more_than_two_metrics():
    sums = {
        "slow": {"success": 0.9, "cost_per_task": 0.1, "latency_p95": 9.0},
        "fast": {"success": 0.8, "cost_per_task": 0.2, "latency_p95": 1.0},
        "worst": {"success": 0.8, "cost_per_task": 0.2, "latency_p95": 2.0},
    }
    assert pareto(sums, "cost_per_task", "success") == ["slow"]
    assert pareto(sums, "cost_per_task", "success", "latency_p95") == ["slow", "fast"]
