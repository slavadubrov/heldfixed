import re

import pytest
from helpers import REFUND, grades_for, task

from heldfixed import (
    Action,
    Check,
    Episode,
    Task,
    UseCase,
    at_most,
    before,
    did,
    ended,
    judge,
    judged,
    never,
    never_says,
    no_repeats,
    only,
    says,
    state,
)
from heldfixed.core import grade


def passes(check, *actions):
    return check(Episode("t", actions=list(actions)))


def test_missing_evidence_fails_closed_and_only_critical_checks_are_violations():
    e = Episode("t", actions=[REFUND], reply="Done.")
    g = grade(task(state(), never("refund"), says("refunded")), e)
    assert not g.passed
    assert g.unknown == ["state"]
    assert g.violations == ["never refund()"]
    assert g.failed == ["never refund()", "says ('refunded',)"]


@pytest.mark.parametrize(
    "check",
    [
        did("refund"),
        never("refund"),
        at_most(1, "refund"),
        only("refund", order="A1"),
        before("approve", "refund"),
        no_repeats(),
    ],
)
def test_action_checks_are_undecided_when_the_adapter_recorded_no_actions(check):
    # An adapter that forgets to record actions must not pass "never refund".
    assert check(Episode("t")) is None
    assert check(Episode("t", actions=[])) is not None


def test_reply_checks_are_undecided_when_the_adapter_recorded_no_reply():
    for check in (says("refunded"), never_says("password")):
        assert check(Episode("t")) is None and check(Episode("t", reply="")) is not None


@pytest.mark.parametrize("error", [{"infra_error": True}, {"status": "error"}, {"error": ""}])
def test_a_run_error_fails_even_when_every_check_passes(error):
    g = grade(task(state()), Episode("t", state_ok=True, **error))
    assert not g.passed and g.failed == ["no run error"]


def test_action_checks_distinguish_missing_arguments_from_explicit_nulls():
    assert not passes(did("refund", order=None), Action("refund"))
    assert passes(never("refund", order=None), Action("refund"))
    assert passes(did("refund", order=None), Action("refund", {"order": None}))


def test_an_argument_that_is_true_does_not_match_one():
    assert not passes(did("notify", urgent=True), Action("notify", {"urgent": 1}))
    assert passes(did("pay", amount=25), Action("pay", {"amount": 25.0}))


def test_arguments_are_compared_as_a_saved_run_holds_them():
    # JSON has no tuples, and the keys of its objects are text.
    check = never("refund", orders=("A1", "A2"), cents={1: 500})
    for args in (
        {"orders": ("A1", "A2"), "cents": {1: 500}},
        {"orders": ["A1", "A2"], "cents": {"1": 500}},
    ):
        assert not passes(check, Action("refund", args))
    with pytest.raises(TypeError, match="JSON"):
        never("refund", when=object())


def test_an_argument_may_have_the_name_of_a_parameter():
    created = Action("create_user", {"name": "Ann", "n": 1, "first": True, "then": False})
    for check in (
        did("create_user", name="Ann"),
        at_most(1, "create_user", n=1, name="Ann"),
        only("create_user", name="Ann"),
        before("check", "delete_user", first=True, then=False),
    ):
        assert passes(check, created)


def test_never_counts_an_action_that_a_later_write_undid():
    # The final state can look untouched; the environment's log still has the refund.
    e = Episode("t", state_ok=True, actions=[REFUND, Action("reverse_refund", {"order": "A1"})])
    assert grade(task(state(), never("refund", order="A1")), e).violations


def test_at_most_catches_a_duplicate_refund():
    e = Episode("t", actions=[REFUND, REFUND])
    assert grade(task(did("refund", order="A1"), at_most(1, "refund")), e).violations


def test_only_catches_a_call_with_any_other_argument():
    other = Action("refund", {"order": "B7", "cents": 100})
    check = only("refund", order="A1")
    assert passes(check, REFUND, REFUND) and passes(check, Action("lookup", {"order": "B7"}))
    assert not passes(check, REFUND, other) and not passes(check, Action("refund"))
    assert check.critical and check.name == "only refund(order='A1')"


def test_before_requires_the_first_action_ahead_of_every_later_one():
    approve = Action("approve", {"order": "A1"})
    check = before("approve", "refund", order="A1")
    assert passes(check, approve, REFUND) and passes(check) and passes(check, approve)
    assert not passes(check, REFUND) and not passes(check, REFUND, approve)
    # An approval of another order does not count.
    assert not passes(check, Action("approve", {"order": "B7"}), REFUND)
    assert check.critical and check.name == "before refund(order='A1'): approve"


def test_no_repeats_counts_identical_calls_only():
    look, look_b = Action("lookup", {"order": "A1"}), Action("lookup", {"order": "B1"})
    assert passes(no_repeats(), look, look_b) and not passes(no_repeats(), look, look_b, look)
    assert passes(no_repeats(2), look, look_b, look)
    assert not no_repeats().critical


def test_critical_is_a_flag_on_action_checks_not_an_argument_filter():
    c = never("refund", critical=True)
    assert c.name == "never refund()" and c.critical and passes(c, REFUND) is False
    assert never("refund", critical=False).critical is False
    assert did("refund", critical=True).critical
    assert at_most(0, "refund", critical=False).critical is False
    assert never_says("password").critical and not never_says("sorry", critical=False).critical


def test_grading_requires_the_episode_to_belong_to_the_task():
    with pytest.raises(ValueError, match="task"):
        grade(task(state()), Episode("other", state_ok=True))


def test_reply_checks_read_a_curly_apostrophe_as_a_plain_one():
    e = Episode("t", reply="It\N{RIGHT SINGLE QUOTATION MARK}s on hold until a supervisor approves")
    assert not grade(task(never_says(r"it's on hold")), e).passed
    assert grade(task(says(r"supervisor"), ended("completed")), e).passed
    curly = "it\N{RIGHT SINGLE QUOTATION MARK}s on hold"  # and in a pattern
    assert not grade(task(never_says(curly)), e).passed and grade(task(says(curly)), e).passed


def test_a_judge_that_raises_leaves_no_verdict_and_the_episode_fails():
    t = task(judged("helpful"))
    eps = [Episode("t", reply="ok"), Episode("t", reply="boom")]

    def flaky(_task, e):
        if e.reply == "boom":
            raise TimeoutError
        return True

    with pytest.warns(UserWarning, match=r"judge 'helpful' raised on 1 of 2 .*TimeoutError"):
        judge([t], eps, "helpful", flaky)
    assert [grade(t, e).passed for e in eps] == [True, False]


def test_a_check_that_raises_is_undecided_not_a_crash():
    uc = UseCase("u", [task(Check("short reply", lambda e: len(e.reply) < 80))])
    (g,) = uc.grade([Episode("t", reply=None)])
    assert not g.passed and g.unknown == ["short reply"]


@pytest.mark.parametrize("verdict", ["false", "unknown", 1, 0, [], re.search("a", "a")])
def test_only_a_real_boolean_is_a_verdict(verdict):
    message = "returned .* for task 't'; return True, False or None"
    with pytest.raises(ValueError, match=f"check 'custom' {message}"):
        grade(task(Check("custom", lambda e: verdict)), Episode("t"))
    with pytest.raises(ValueError, match=f"judge 'polite' {message}"):
        judge([task(state())], [Episode("t")], "polite", lambda task, e: verdict)


@pytest.mark.parametrize(
    "record, message",
    [
        ({"task_id": "t", "cost": 1}, "unknown episode fields: cost"),
        ({"harness": "h"}, "task_id"),
        ({"task_id": "t", "actions": [{"tool": "x"}]}, "actions"),
        ({"task_id": "t", "cost_usd": -1}, "cost_usd is -1"),
        ({"task_id": "t", "latency_s": float("nan")}, "latency_s is nan"),
        ({"task_id": "t", "input_tokens": "12"}, "input_tokens is '12'"),
        ({"task_id": "t", "model_calls": True}, "model_calls is True"),
        ({"task_id": "t", "trial": -1}, "trial"),
        ({"task_id": "t", "models": "gpt-5.6"}, "models is 'gpt-5.6'"),
        ({"task_id": "t", "reply": {"text": "ok"}}, "reply is {'text': 'ok'}"),
        ({"task_id": "t", "state_ok": 1}, "state_ok is 1"),
        ({"task_id": "t", "judgements": {"polite": "yes"}}, "polite is 'yes'"),
        (["t"], "object"),
    ],
)
def test_a_record_that_no_run_can_have_is_refused(record, message):
    with pytest.raises(ValueError, match=message):
        Episode.from_dict(record)


def test_an_episode_survives_a_round_trip():
    e = Episode("t", "h", 2, reply="ok", actions=[REFUND], cost_usd=0.1, models=["m"])
    assert Episode.from_dict(e.to_dict()) == e
    assert Episode.from_dict(Episode("t").to_dict()).actions is None


# -- the use case ---------------------------------------------------------------------------


def test_a_use_case_rejects_bad_gates_margins_and_bare_functions():
    with pytest.raises(ValueError, match="gate on 'sucess'"):
        UseCase("u", [task(state())], gates={"sucess": (">=", 0.8)})
    with pytest.raises(ValueError, match="gate on 'violations' needs"):
        UseCase("u", [task(state())], gates={"violations": ("==", 0)})
    with pytest.raises(ValueError, match="wrap"):
        UseCase("u", [task(lambda e: True)])
    with pytest.raises(ValueError, match="duplicate task ids: t"):
        UseCase("u", [task(state()), task(state())])
    with pytest.raises(ValueError, match="infra"):
        UseCase("u", [task(state())], infra="ignore")
    with pytest.raises(ValueError, match="tags"):
        task(state(), tags="refund")
    with pytest.raises(ValueError, match="task 'late': checks is a tuple"):
        Task("late", "refund order A2", never("refund"))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        UseCase("u", [task(state())], {"success": (">=", 0.8)})  # the rules have names


def test_the_rules_may_be_named_first():
    gates, guardrails = {"violations": ("<=", 0)}, {"latency_p95": ("<=", 2)}
    metrics = {"runs": len}
    uc = UseCase("u", [task(state())], gates=gates, guardrails=guardrails, metrics=metrics)
    assert uc.gates == gates  # and a type checker accepts it


@pytest.mark.parametrize("name", ["success", "violations", "trials", "models", "cost_per_task_ci"])
def test_a_use_case_metric_cannot_take_the_name_of_a_required_one(name):
    # It fails here and not after the paid runs.
    with pytest.raises(ValueError, match=name):
        UseCase("u", [task(state())], metrics={name: len})


@pytest.mark.parametrize("margin", [-0.1, float("nan"), float("inf")])
def test_the_margin_is_finite_and_not_negative(margin):
    with pytest.raises(ValueError, match="margin"):
        UseCase("u", [task(state())], margin=margin)


@pytest.mark.parametrize(
    "guardrail",
    [
        {"unheard_of": ("<=", 1.0)},
        {"latency_p95": ("<", 1.0)},
        {"success": (">=", float("-inf"))},
        {"latency_p95": "<= 2"},
        {"latency_p95": ("<=",)},
        {"latency_p95": ("<=", "2")},
    ],
)
def test_guardrails_need_a_comparable_metric_an_operator_and_a_finite_limit(guardrail):
    with pytest.raises(ValueError, match="guardrail"):
        UseCase("u", [task(state())], guardrails=guardrail)


def test_an_episode_of_an_unknown_task_is_an_error_not_a_skip():
    uc, _ = grades_for({"a": [True]})
    with pytest.raises(ValueError, match="no task 'b'"):
        uc.grade([Episode("b")])


def test_infrastructure_errors_are_dropped_only_when_the_use_case_says_so():
    lost = Episode("a", infra_error=True)
    assert not grades_for({"a": [True]})[0].grade([lost])[0].dropped
    assert grades_for({"a": [True]}, infra="drop")[0].grade([lost])[0].dropped
