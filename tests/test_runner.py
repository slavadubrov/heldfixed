import json

import pytest
from helpers import task

from heldfixed import (
    Action,
    Check,
    Episode,
    Task,
    UseCase,
    at_most,
    did,
    ended,
    judged,
    load_runs,
    never,
    never_says,
    run,
    says,
    state,
)
from heldfixed.runner import comparable, fingerprint, load, save

FROZEN = {"model": "m"}


def passing(tasks, trial):
    return [Episode(t.id, state_ok=True) for t in tasks]


def cases(n=1, **more):
    return UseCase("u", [task(state(), id=f"t{i}") for i in range(n)], **more)


def lines(folder):
    return (folder / "episodes.jsonl").read_text().splitlines()


def test_run_records_a_missing_episode_as_an_error_and_writes_a_manifest(tmp_path):
    def adapter(tasks, trial):  # returns nothing for the second task
        return [Episode("t0", state_ok=True)]

    eps = run(cases(2), {"h": adapter}, trials=2, frozen=FROZEN, out=tmp_path)
    assert [(e.task_id, e.trial, e.error) for e in eps] == [
        ("t0", 0, None),
        ("t1", 0, "no episode returned"),
        ("t0", 1, None),
        ("t1", 1, "no episode returned"),
    ]
    assert eps[1].infra_error and eps[1].harness == "h"
    assert load(tmp_path / "episodes.jsonl") == eps
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["frozen"] == FROZEN and manifest["trials"] == 2 and manifest["finished"]
    assert manifest["evaluator"].startswith("heldfixed ")


@pytest.mark.parametrize(
    "change, message",
    [
        ({"frozen": {}}, "model"),
        ({"frozen": {"model": None}}, "model"),
        ({"trials": 0}, "trials"),
        ({"trials": True}, "trials"),
        ({"harnesses": {}}, "harness"),
        ({"split": "test"}, "no tasks in split 'test'"),
        ({"resume": True}, "resume needs a folder"),
    ],
)
def test_run_refuses_to_start_on_a_setup_that_cannot_be_compared(change, message):
    setup = {"harnesses": {"h": passing}, "trials": 1, "frozen": FROZEN, **change}
    with pytest.raises(ValueError, match=message):
        run(cases(), setup.pop("harnesses"), **setup)


def test_run_snapshots_tasks_and_episodes():
    uc = UseCase("u", [Task("t", {"values": ["fixed"]}, (state(),))])
    reused = Episode("t", state_ok=True, actions=[])

    def adapter(tasks, trial):
        assert tasks[0].input == {"values": ["fixed"]}
        tasks[0].input["values"].clear()
        reused.actions.append(Action("refund", {"items": ("a", "b")}))
        tasks.clear()
        return [reused]

    eps = run(uc, {"a": adapter, "b": adapter}, trials=2, frozen=FROZEN)
    # Calls happen in the order a, b, b, a; the episodes come back trial by trial.
    assert [(e.harness, e.trial, len(e.actions)) for e in eps] == [
        ("a", 0, 1),
        ("b", 0, 2),
        ("a", 1, 4),
        ("b", 1, 3),
    ]
    assert reused.harness == ""
    # What run() returns is what load() would: a tuple is a list in both.
    assert eps[0].actions[0].args == {"items": ["a", "b"]}


def test_run_rotates_each_harness_through_every_execution_position():
    order = []

    def adapter(name):
        def run_tasks(tasks, trial):
            order.append((trial, name))
            return passing(tasks, trial)

        return run_tasks

    run(cases(), {name: adapter(name) for name in "abc"}, trials=3, frozen=FROZEN)
    assert order == [
        (trial, name) for trial, names in enumerate(("abc", "bca", "cab")) for name in names
    ]


@pytest.mark.parametrize("ids", [["t0", "t0"], ["t0", "unexpected"]])
def test_run_rejects_duplicate_or_unrequested_episodes(ids):
    with pytest.raises(ValueError, match="episode"):
        run(cases(), {"h": lambda ts, trial: map(Episode, ids)}, trials=1, frozen=FROZEN)


def test_run_rejects_anything_that_is_not_an_episode():
    with pytest.raises(TypeError, match="'h' returned 'done', not an Episode"):
        run(cases(), {"h": lambda ts, trial: ["done"]}, trials=1, frozen=FROZEN)


def test_an_adapter_outage_costs_one_trial_and_is_warned_about_once():
    def adapter(tasks, trial):
        if trial > 0:
            raise TimeoutError("request failed")
        return passing(tasks, trial)

    with pytest.warns(UserWarning, match="TimeoutError") as caught:
        eps = run(cases(), {"h": adapter}, trials=3, frozen=FROZEN)
    assert len(caught) == 1
    assert [g.passed for g in cases().grade(eps)] == [True, False, False]
    assert eps[1].infra_error and eps[1].status == "error"
    assert eps[1].error == "adapter raised TimeoutError('request failed')"


def test_an_adapter_that_yields_keeps_what_it_finished_before_an_error(tmp_path):
    def adapter(tasks, trial):
        for i, t in enumerate(tasks):
            if i == 2:
                raise ConnectionError("down")
            yield Episode(t.id, state_ok=True)
            assert len(lines(tmp_path)) == i + 1  # each episode is on disk at once

    with pytest.warns(UserWarning, match="ConnectionError"):
        eps = run(cases(3), {"h": adapter}, trials=1, frozen=FROZEN, out=tmp_path)
    assert [e.infra_error for e in eps] == [False, False, True]


def test_an_impossible_or_unsaveable_episode_stops_the_run_at_once(tmp_path):
    calls = []

    def adapter(**bad):
        def f(tasks, trial):
            calls.append(trial)
            return [Episode("t0", state_ok=True, **bad)]

        return f

    with pytest.raises(TypeError) as caught:
        run(cases(), {"h": adapter(extra={"at": object()})}, trials=5, frozen=FROZEN)
    assert calls == [0] and "harness 'h', task 't0'" in caught.value.__notes__[-1]
    with pytest.raises(ValueError, match="cost_usd"):
        run(cases(), {"h": adapter(cost_usd=-1.0)}, trials=5, frozen=FROZEN)
    assert calls == [0, 0]


# -- a run that stopped ---------------------------------------------------------------------


def interrupted(tmp_path, trials=3):
    """Two harnesses on two tasks; Ctrl-C arrives in the middle of the second trial."""
    calls = []

    def adapter(name, stop=False):
        def f(tasks, trial):
            for t in tasks:
                if stop and trial == 1 and t.id == "t1":
                    raise KeyboardInterrupt
                calls.append((name, trial, t.id))
                yield Episode(t.id, state_ok=True)

        return f

    with pytest.raises(KeyboardInterrupt):
        run(
            cases(2),
            {"a": adapter("a", stop=True), "b": adapter("b")},
            trials=trials,
            frozen=FROZEN,
            out=tmp_path,
        )
    return calls, {"a": adapter("a"), "b": adapter("b")}


def test_an_interrupted_run_resumes_with_only_what_is_missing(tmp_path):
    calls, harnesses = interrupted(tmp_path)
    assert calls[-1] == ("a", 1, "t0") and len(calls) == len(lines(tmp_path)) == 7
    with open(tmp_path / "episodes.jsonl", "a") as f:
        f.write('{"task_id": "t1", "harn')  # the process died in the middle of a write
    eps = run(cases(2), harnesses, trials=3, frozen=FROZEN, out=tmp_path, resume=True)
    assert len(calls) == len(set(calls)) == 12  # nothing ran twice
    assert load(tmp_path / "episodes.jsonl") == eps
    assert [(e.trial, e.harness, e.task_id) for e in eps] == [
        (trial, h, t) for trial in range(3) for h in "ab" for t in ("t0", "t1")
    ]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["finished"] and len(manifest["resumed"]) == 1


def test_resuming_runs_infrastructure_errors_again_but_never_failures(tmp_path):
    def flaky(tasks, trial):
        return [
            Episode("t0", state_ok=False),
            Episode("t1", status="error", infra_error=True, error="429"),
        ]

    run(cases(2), {"h": flaky}, trials=1, frozen=FROZEN, out=tmp_path)
    seen = []

    def healthy(tasks, trial):
        seen.extend(t.id for t in tasks)
        return passing(tasks, trial)

    eps = run(cases(2), {"h": healthy}, trials=1, frozen=FROZEN, out=tmp_path, resume=True)
    assert seen == ["t1"] and [e.state_ok for e in eps] == [False, True]
    run(cases(2), {"h": healthy}, trials=1, frozen=FROZEN, out=tmp_path, resume=True)
    assert seen == ["t1"]  # a finished run costs nothing to open again


def test_resuming_can_add_trials_but_not_change_the_evaluation(tmp_path):
    run(cases(), {"h": passing}, trials=2, frozen=FROZEN, out=tmp_path)
    more = {"trials": 3, "frozen": FROZEN, "out": tmp_path, "resume": True}
    assert len(run(cases(), {"h": passing}, **more)) == 3
    for harnesses, uc, change, message in (
        ({"h": passing}, cases(), {"trials": 2}, "3 trials"),
        ({"h": passing, "g": passing}, cases(), {}, "harnesses"),
        ({"h": passing}, cases(), {"frozen": {"model": "other"}}, "frozen differs"),
        ({"h": passing}, cases(2), {}, "fingerprint differs"),
    ):
        with pytest.raises(ValueError, match=message):
            run(uc, harnesses, **{**more, **change})
    assert len(lines(tmp_path)) == 3


def test_a_folder_with_results_is_never_overwritten(tmp_path):
    run(cases(), {"h": passing}, trials=1, frozen=FROZEN, out=str(tmp_path))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="resume=True"):
        run(cases(), {"h": passing}, trials=1, frozen=FROZEN, out=tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    (tmp_path / "manifest.json").unlink()
    with pytest.raises(ValueError, match="no manifest"):
        run(cases(), {"h": passing}, trials=1, frozen=FROZEN, out=tmp_path, resume=True)


def test_a_failed_save_keeps_the_previous_file(tmp_path):
    path = tmp_path / "episodes.jsonl"
    save([Episode("original", reply="返金")], path)
    original = path.read_bytes()
    with pytest.raises(TypeError):
        save([Episode("replacement"), Episode("invalid", extra={"value": object()})], path)
    assert path.read_bytes() == original and load(path)[0].reply == "返金"
    assert list(tmp_path.iterdir()) == [path]


def test_load_names_the_line_it_cannot_read(tmp_path):
    path = tmp_path / "episodes.jsonl"
    path.write_text('{"task_id": "t"}\n{"task_id": "t", "cost_usd": -1}\n')
    with pytest.raises(ValueError, match=r"episodes.jsonl, line 2: .*cost_usd"):
        load(path)
    path.write_text('{"task_id": "t"}\nnot json\n')
    with pytest.raises(ValueError, match="line 2"):
        load(path)


# -- what makes two runs comparable ---------------------------------------------------------


def test_changing_a_check_changes_the_fingerprint_and_blocks_comparison():
    a, b = fingerprint([task(says("refunded"))]), fingerprint([task(says("refund"))])
    m = {"usecase": "u", "usecase_version": "1", "split": "dev", "frozen": {"model": "x"}}
    comparable({**m, "fingerprint": a}, {**m, "fingerprint": a})
    with pytest.raises(ValueError, match="fingerprint"):
        comparable({**m, "fingerprint": a}, {**m, "fingerprint": b})
    with pytest.raises(ValueError, match="frozen"):
        comparable({**m, "fingerprint": a}, {**m, "fingerprint": a, "frozen": {"model": "y"}})
    for key in ("usecase", "usecase_version", "split", "frozen", "fingerprint"):
        incomplete = {k: v for k, v in {**m, "fingerprint": a}.items() if k != key}
        with pytest.raises(ValueError, match=key):
            comparable(incomplete, incomplete)


def test_criticality_and_pattern_boundaries_are_part_of_the_fingerprint():
    check = Check("custom", lambda e: True)
    critical = Check("custom", check.fn, critical=True)
    assert fingerprint([task(check)]) != fingerprint([task(critical)])
    assert fingerprint([task(says("a", "b"))]) != fingerprint([task(says("a & b"))])
    assert fingerprint([task(ended("a", "b"))]) != fingerprint([task(ended("a|b"))])


def test_the_fingerprint_is_the_one_harness_evals_wrote():
    # Runs saved by harness-evals 0.9 stay comparable. The value comes from that version.
    tasks = [
        Task(
            "refund",
            {"order": "A1"},
            (did("refund", order="A1"), never("refund", order="B1"), says(r"refunded")),
            tags=("x",),
        ),
        Task(
            "late",
            "ana: refund A2",
            (
                at_most(1, "refund"),
                never_says("sorry"),
                ended("completed"),
                state(),
                judged("kind"),
            ),
            cluster="ana",  # how results are analysed, not what was run
        ),
    ]
    assert fingerprint(tasks) == "bb3c68f76eeed87c"


# -- saved runs -----------------------------------------------------------------------------


def saved(tmp_path, name, uc, frozen=FROZEN, trials=2):
    run(uc, {name: passing}, trials=trials, frozen=frozen, out=tmp_path / name)
    return tmp_path / name


def test_saved_runs_come_back_graded_by_harness(tmp_path):
    uc = cases(2)
    a, b = saved(tmp_path, "a", uc), saved(tmp_path, "b", uc)
    runs = load_runs(uc, a, b / "episodes.jsonl")
    assert {h: len(gs) for h, gs in runs.items()} == {"a": 4, "b": 4}


@pytest.mark.parametrize("change", ["model", "checks", "version", "missing", "unfinished", "again"])
def test_saved_runs_that_cannot_be_compared_are_refused(tmp_path, change):
    uc = cases()
    a = saved(tmp_path, "a", uc)
    b = saved(tmp_path, "b", uc, frozen={"model": "other" if change == "model" else "m"})
    if change == "checks":
        uc = UseCase("u", [task(says("changed"), id="t0")])
    elif change == "version":
        uc.version = "2"
    elif change == "missing":
        (b / "manifest.json").unlink()
    elif change == "unfinished":
        manifest = json.loads((b / "manifest.json").read_text())
        del manifest["finished"]
        (b / "manifest.json").write_text(json.dumps(manifest))
    elif change == "again":
        b = a
    message = {
        "model": "frozen differs",
        "checks": "fingerprint differs",
        "version": "usecase_version differs",
        "missing": "manifest.json",
        "unfinished": "did not finish",
        "again": "more than one",
    }[change]
    with pytest.raises((ValueError, OSError), match=message):
        load_runs(uc, a, b)


@pytest.mark.parametrize("change", ["task", "trial", "duplicate", "extra", "late", "none"])
def test_saved_runs_need_every_task_and_trial_exactly_once(tmp_path, change):
    uc = cases(3)
    path = saved(tmp_path, "a", uc) / "episodes.jsonl"
    eps = load(path)
    if change == "task":
        eps = [e for e in eps if e.task_id != "t2"]
    elif change == "trial":
        eps.pop()
    elif change == "duplicate":
        eps.append(eps[0])
    elif change == "extra":
        eps[0].task_id = "unexpected"
    elif change == "late":
        eps[0].trial = 2
    elif change == "none":
        eps = []
    save(eps, path)
    with pytest.raises(ValueError, match=r"task|trial|no episodes"):
        load_runs(uc, path)
