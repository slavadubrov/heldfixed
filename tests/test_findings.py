import pytest
from helpers import REFUND, grades_for, task

from heldfixed import (
    Action,
    Check,
    Episode,
    Task,
    UseCase,
    did,
    ended,
    judged,
    lint,
    never,
    says,
    state,
)


def rules(findings):
    return {f.rule: f for f in findings}


def suite(n, *checks, **more):
    return [task(*(checks or (did("refund"),)), id=f"t{i}", **more) for i in range(n)]


def episodes(pattern, harness="h", **fields):
    """Runs that did something, so that no two of them look like a repeat by accident."""
    return [
        Episode(t, harness, i, state_ok=ok, reply=f"{t} {i}", **fields)
        for t, oks in pattern.items()
        for i, ok in enumerate(oks)
    ]


# -- the tasks ------------------------------------------------------------------------------


def test_a_sound_use_case_has_no_findings():
    assert lint(UseCase("u", suite(8, did("refund"), never("refund", order="B1")))) == []


def test_a_task_without_checks_passes_every_run():
    f = rules(lint(UseCase("u", [*suite(6), Task("bare", "hello", ())])))
    assert f["no-checks"].level == "error" and f["no-checks"].tasks == ("bare",)
    assert list(f) == ["no-checks"]  # one finding for one cause


def test_a_harness_that_does_nothing_must_fail_every_task():
    tasks = [
        *suite(6),
        task(never("refund"), ended("completed"), id="passes"),
        task(state(), id="environment decides"),
        task(never("refund"), judged("polite"), id="judge decides"),
        task(says("refunded"), id="fails"),
    ]
    found = [f for f in lint(UseCase("u", tasks)) if f.rule == "empty-passes"]
    assert [(f.level, f.tasks) for f in found] == [
        ("error", ("passes",)),
        ("warning", ("environment decides", "judge decides")),
    ]


def test_a_check_that_raises_on_an_empty_run_does_not_stop_the_lint():
    broken = Check("first action", lambda e: e.actions[0].name == "refund")
    f = rules(lint(UseCase("u", [*suite(6), task(broken, id="custom")])))
    assert f["empty-passes"].level == "warning" and f["empty-passes"].tasks == ("custom",)


def test_tasks_with_one_input_must_share_a_cluster():
    same = [Task(f"copy {i}", {"message": "refund A1"}, (did("refund"),)) for i in range(2)]
    f = rules(lint(UseCase("u", [*suite(6), *same])))
    assert f["same-input"].level == "warning" and f["same-input"].tasks == ("copy 0", "copy 1")
    grouped = [Task(t.id, t.input, t.checks, cluster="A1") for t in same]
    assert lint(UseCase("u", [*suite(6), *grouped])) == []


def test_an_input_in_two_splits_is_an_error():
    leak = [Task(s, "refund A1", (did("refund"),), split=s, cluster="A1") for s in ("dev", "test")]
    more = [task(did("refund"), id=f"{s}{i}", split=s) for s in ("dev", "test") for i in range(6)]
    f = rules(lint(UseCase("u", [*more, *leak])))
    assert f["split-leak"].level == "error" and f["split-leak"].tasks == ("dev", "test")
    assert list(f) == ["split-leak"]


def test_a_split_that_is_too_small_to_decide_is_named():
    tasks = suite(6) + [task(did("refund"), id=f"v{i}", split="val") for i in range(5)]
    (f,) = lint(UseCase("u", tasks))
    assert f.rule == "few-tasks" and "split 'val' has 5" in f.message
    # Ten tasks from two customers are two observations.
    by_customer = [task(did("refund"), id=f"t{i}", cluster=f"c{i % 2}") for i in range(10)]
    (f,) = lint(UseCase("u", by_customer))
    assert f.rule == "few-tasks" and "split 'dev' has 2" in f.message


def test_a_margin_that_no_result_can_reach_is_named():
    (f,) = lint(UseCase("u", suite(16), margin=0.1))
    assert f.rule == "margin-unreachable" and "0.171" in f.message and "0.1 " in f.message
    assert lint(UseCase("u", suite(16), margin=0.18)) == []


# -- the runs -------------------------------------------------------------------------------


def test_tasks_with_one_result_everywhere_cannot_separate_harnesses():
    uc, _ = grades_for({f"t{i}": [True] for i in range(8)})
    a = {f"t{i}": [i > 1, i > 0] for i in range(8)}  # t0 never passes, t1 sometimes
    found = rules(lint(uc, episodes(a, "a") + episodes(a, "b")))
    assert found["never-passes"].tasks == ("t0",)
    assert found["always-passes"].tasks == tuple(f"t{i}" for i in range(2, 8))
    assert "6 of 8" in found["always-passes"].message
    # One harness alone says nothing about what separates two.
    assert "always-passes" not in rules(lint(uc, episodes(a, "a")))


def test_repeats_that_are_identical_add_no_information():
    uc, _ = grades_for({f"t{i}": [True] for i in range(10)})
    fixed = [
        Episode(f"t{i}", "code", n, reply="done", actions=[REFUND])
        for i in range(10)
        for n in (0, 1)
    ]
    varied = episodes({f"t{i}": [True, False] for i in range(10)}, "model")
    f = rules(lint(uc, fixed + varied))["identical-repeats"]
    assert f.level == "warning" and "'code'" in f.message and "10 of 10" in f.message
    # Runs that recorded neither a reply nor actions are not known to be identical.
    silent = [Episode(f"t{i}", "code", n) for i in range(10) for n in (0, 1)]
    assert "identical-repeats" not in rules(lint(uc, silent))


@pytest.mark.parametrize(
    "reported, frozen, other",
    [
        ("gpt-5.6-mini", "gpt-5.6-mini", False),
        ("openai/gpt-5.6-mini", "gpt-5.6-mini", False),
        ("gpt-5.6-mini-2026-07-14", "openai/gpt-5.6-mini", False),
        ("claude-haiku-5-5-20260901", "claude-haiku-5-5", False),
        ("openai:gpt-5.6-mini", "gpt-5.6-mini", False),
        ("gpt-5.6", "gpt-5.6-mini", True),
        ("qwen3:8b", "llama3:8b", True),
        ("typesafe/jev", "gpt-5.6-mini", True),
        ("jev", ["gpt-5.6-mini", "typesafe/jev"], False),
        ("gpt-5.6-2026-08-06", "gpt-5.6-2026-11-20", True),
        ("openai/gpt-5.6-2026-08-06", "gpt-5.6-2026-08-06", False),
    ],
)
def test_a_model_that_was_not_held_fixed_is_an_error(reported, frozen, other):
    uc, _ = grades_for({f"t{i}": [True] for i in range(6)})
    runs = episodes({f"t{i}": [True] for i in range(6)}, models=[reported])
    found = rules(lint(uc, runs, {"model": frozen}))
    assert ("other-model" in found) == other
    if other:
        assert found["other-model"].level == "error" and reported in found["other-model"].message


def test_a_first_trial_that_costs_more_than_the_others_is_a_warm_up():
    uc, _ = grades_for({f"t{i}": [True] for i in range(8)})
    runs = episodes({f"t{i}": [True, False, True] for i in range(8)}, "cached")
    steady = episodes({f"t{i}": [True, False, True] for i in range(8)}, "steady")
    for e in runs + steady:
        base = 0.001 * (1 + int(e.task_id[1:]) / 10)
        e.cost_usd = base * (1.5 if e.trial == 0 and e.harness == "cached" else 1)
    f = rules(lint(uc, runs + steady))["cost-drift"]
    assert "'cached'" in f.message and "50% more" in f.message


def test_many_infrastructure_errors_are_named():
    uc, _ = grades_for({f"t{i}": [True] for i in range(10)})
    runs = episodes({f"t{i}": [True, True] for i in range(10)})
    for e in runs[:2]:
        e.infra_error, e.error = True, "HTTP 503"
    f = rules(lint(uc, runs))["infra-errors"]
    assert "2 of 20" in f.message and "HTTP 503" in f.message
    runs[1].infra_error = False
    assert "infra-errors" not in rules(lint(uc, runs))  # 5% or less


def test_actions_are_compared_with_their_arguments():
    uc, _ = grades_for({f"t{i}": [True] for i in range(6)})
    runs = [
        Episode(f"t{i}", "h", n, reply="done", actions=[Action("search", {"q": n})])
        for i in range(6)
        for n in (0, 1)
    ]
    assert "identical-repeats" not in rules(lint(uc, runs))
