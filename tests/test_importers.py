import json
import zipfile

import pytest

from heldfixed import compare, load_runs, save_run
from heldfixed.importers import from_harbor, from_inspect
from heldfixed.runner import saved_usecase

# -- Harbor ---------------------------------------------------------------------------------


def trial(root, task, n, reward=1.0, **changes):
    """Write one trial's result.json, shaped as Harbor 0.31 writes it."""
    folder = root / f"{task}__{n}"
    folder.mkdir(parents=True)
    result = {
        "task_name": task,
        "trial_name": folder.name,
        "task_checksum": f"sum of {task}",
        "source": "terminal-bench",
        "agent_info": {
            "name": "codex",
            "version": "1.0",
            "model_info": {"name": "gpt-5.6", "provider": "openai"},
        },
        "agent_result": {
            "n_input_tokens": 1000,
            "n_cache_tokens": 800,
            "n_output_tokens": 50,
            "cost_usd": 0.25,
        },
        "verifier_result": {"rewards": {"reward": reward}},
        "exception_info": None,
        "step_results": None,
        "started_at": f"2026-12-01T00:0{n}:00Z",
        "agent_execution": {
            "started_at": f"2026-12-01T00:0{n}:10Z",
            "finished_at": f"2026-12-01T00:0{n}:40.5Z",
        },
        **changes,
    }
    (folder / "result.json").write_text(json.dumps(result))


def exception(kind, valid=None):
    info = {"exception_type": kind, "exception_message": "no answer", "exception_traceback": ""}
    return {"exception_info": info} | ({} if valid is None else {"reward_valid": valid})


def test_harbor_trials_become_episodes(tmp_path):
    (tmp_path / "result.json").write_text('{"n_total_trials": 3}')  # the summary of the job
    trial(tmp_path, "b", 2, reward=0.0)  # started after the other trial of b
    trial(tmp_path, "b", 1)
    trial(tmp_path, "a", 1)
    usecase, episodes, frozen = from_harbor(tmp_path)
    assert [(e.task_id, e.harness, e.trial, e.state_ok) for e in episodes] == [
        ("a", "codex", 0, True),
        ("b", "codex", 0, True),
        ("b", "codex", 1, False),
    ]
    e = episodes[0]
    assert (e.cost_usd, e.latency_s, e.input_tokens, e.output_tokens) == (0.25, 30.5, 1000, 50)
    assert e.models == ["gpt-5.6"] and e.status == "completed" and e.actions is None
    assert frozen == {"model": "gpt-5.6"}
    assert [t.id for t in usecase.tasks] == ["a", "b"] and usecase.tasks[0].tags == (
        "terminal-bench",
    )


def test_a_harbor_trial_without_a_valid_reward_is_an_infrastructure_error(tmp_path):
    trial(tmp_path, "setup", 1, verifier_result=None, **exception("EnvironmentStartTimeoutError"))
    trial(tmp_path, "invalid", 1, **exception("VerifierTimeoutError", valid=False))
    trial(tmp_path, "slow", 1, reward=0.0, **exception("AgentTimeoutError", valid=True))
    trial(tmp_path, "older", 1, **exception("AgentTimeoutError"))
    _, episodes, _ = from_harbor(tmp_path)
    got = {e.task_id: (e.infra_error, e.state_ok, e.status) for e in episodes}
    assert got == {
        "setup": (True, None, "EnvironmentStartTimeoutError"),
        "invalid": (True, None, "VerifierTimeoutError"),
        "slow": (False, False, "AgentTimeoutError"),  # the harness ran out of time
        "older": (False, True, "AgentTimeoutError"),  # Harbor wrote no reward_valid then
    }
    errors = {e.task_id: e.error for e in episodes}
    assert errors["setup"] == "EnvironmentStartTimeoutError: no answer" and not errors["slow"]


def test_harbor_steps_are_added_up(tmp_path):
    steps = [
        {
            "agent_result": {"n_input_tokens": 10, "n_output_tokens": 1, "cost_usd": cost},
            "agent_execution": {
                "started_at": "2026-12-01T00:00:00Z",
                "finished_at": "2026-12-01T00:00:05Z",
            },
        }
        for cost in (0.1, 0.2)
    ]
    trial(tmp_path, "a", 1, agent_result=None, agent_execution=None, step_results=steps)
    (e,) = from_harbor(tmp_path)[1]
    assert e.cost_usd == pytest.approx(0.3) and (e.input_tokens, e.latency_s) == (20, 10.0)
    steps[1]["agent_result"]["cost_usd"] = None
    trial(tmp_path, "b", 1, agent_result=None, agent_execution=None, step_results=steps)
    assert from_harbor(tmp_path)[1][1].cost_usd is None  # half a cost is not a cost


def test_a_partial_reward_passes_only_above_the_bar_you_set(tmp_path):
    trial(tmp_path, "a", 1, reward=0.6)
    assert from_harbor(tmp_path)[1][0].state_ok is False
    assert from_harbor(tmp_path, passing=0.5)[1][0].state_ok is True
    trial(tmp_path, "b", 1, verifier_result={"rewards": {"tests": 1, "style": 0}})
    with pytest.raises(ValueError, match=r"score=.*style, tests"):
        from_harbor(tmp_path)
    assert [e.state_ok for e in from_harbor(tmp_path / "b__1", score="tests")[1]] == [True]


def agent(name="codex", version="1.0", model="gpt-5.6"):
    return {"agent_info": {"name": name, "version": version, "model_info": {"name": model}}}


def test_an_import_holds_one_model_and_one_version_of_a_harness(tmp_path):
    trial(tmp_path, "a", 1)
    trial(tmp_path, "a", 2, **agent(model="gpt-5.6-mini"))
    with pytest.raises(ValueError, match=r"model=.*gpt-5.6, gpt-5.6-mini"):
        from_harbor(tmp_path)
    assert len(from_harbor(tmp_path, model="gpt-5.6-mini")[1]) == 1
    trial(tmp_path / "new", "a", 1, **agent(version="2.0"))
    with pytest.raises(ValueError, match=r"'codex'.*1.0, 2.0"):
        from_harbor(tmp_path, model="gpt-5.6")
    assert from_harbor(tmp_path / "new", harness="codex 2")[1][0].harness == "codex 2"


def test_a_task_that_changed_between_trials_is_refused(tmp_path):
    trial(tmp_path, "a", 1)
    trial(tmp_path, "a", 2, task_checksum="edited")
    with pytest.raises(ValueError, match="task 'a' changed"):
        from_harbor(tmp_path)


def test_a_folder_without_runs_is_an_error(tmp_path):
    for load in (from_harbor, from_inspect):
        with pytest.raises(ValueError, match=r"no .* under"):
            load(tmp_path)


# -- Inspect --------------------------------------------------------------------------------


def model_event(tokens=10, cost=0.01, **more):
    usage = {"input_tokens": tokens, "input_tokens_cache_read": 5, "output_tokens": 2}
    output = {"usage": {**usage, "total_cost": cost}}
    return {"event": "model", "model": "m", "output": output, **more}


def sample(sid, epoch, value="C", **changes):
    """One sample, shaped as Inspect 0.3 writes it."""
    return {
        "id": sid,
        "epoch": epoch,
        "uuid": f"{sid}-{epoch}",
        "input": f"question {sid}",
        "target": "42",
        "output": {"completion": f"answer {epoch}"},
        "scores": {"match": {"value": value}},
        "model_usage": {},
        "events": [
            model_event(),
            {"event": "tool", "function": "search", "arguments": {"q": "42"}},
            model_event(),
            {"event": "span_begin", "type": "scorers"},
            model_event(9000, 5.0, model="judge"),  # it is not part of the harness
        ],
        "working_time": 1.5,
        "total_time": 4.0,
        **changes,
    }


def log(folder, name, samples, solver="react", task="gaia", created="2026-12-01", model="m"):
    folder.mkdir(parents=True, exist_ok=True)
    header = {
        "version": 2,
        "status": "success",
        "eval": {"task": task, "model": model, "solver": solver, "created": created},
        "plan": {"steps": [{"solver": "system_message"}, {"solver": "generate"}]},
    }
    path = folder / name
    if path.suffix == ".json":
        path.write_text(json.dumps({**header, "samples": samples}))
        return
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("header.json", json.dumps(header))
        for s in samples:
            z.writestr(f"samples/{s['id']}_epoch_{s['epoch']}.json", json.dumps(s))
        z.writestr("summaries.json", "[]")


@pytest.mark.parametrize("name", ["one.json", "one.eval"])
def test_inspect_samples_become_episodes(tmp_path, name):
    log(tmp_path, name, [sample("q1", 1), sample("q1", 2, "I"), sample(2, 1, 1.0)])
    (tmp_path / "eval-set.json").write_text("{}")  # not a log
    usecase, episodes, frozen = from_inspect(tmp_path)
    assert [(e.task_id, e.harness, e.trial, e.state_ok) for e in episodes] == [
        ("gaia/2", "react", 0, True),
        ("gaia/q1", "react", 0, True),
        ("gaia/q1", "react", 1, False),
    ]
    e = episodes[1]
    assert (e.model_calls, e.input_tokens, e.output_tokens) == (2, 30, 4)
    assert e.cost_usd == pytest.approx(0.02) and e.latency_s == 1.5 and e.reply == "answer 1"
    assert [(a.name, a.args) for a in e.actions] == [("search", {"q": "42"})]
    assert e.models == ["m"] and frozen == {"model": "m"}
    assert usecase.tasks[0].tags == ("gaia",)


def test_a_repeated_evaluation_adds_trials_and_a_retry_does_not(tmp_path):
    log(tmp_path, "b.json", [sample("q", 1, "I", uuid="new")], created="2026-12-02")
    log(tmp_path, "a.json", [sample("q", 1)], created="2026-12-01")
    log(tmp_path, "retry.json", [sample("q", 1)], created="2026-12-03")  # copies finished ones
    _, episodes, _ = from_inspect(tmp_path)
    assert [(e.trial, e.state_ok) for e in episodes] == [(0, True), (1, False)]


def test_an_inspect_error_is_an_infrastructure_error_and_a_limit_is_a_status(tmp_path):
    failed = sample("a", 1, error={"message": "connection reset"}, scores=None)
    cut = sample("b", 1, "I", limit={"type": "message", "limit": 30})
    log(tmp_path, "one.json", [failed, cut])
    a, b = from_inspect(tmp_path)[1]
    assert a.infra_error and a.error == "connection reset" and a.state_ok is None
    assert not b.infra_error and b.status == "message limit" and b.state_ok is False


def test_an_inspect_harness_is_its_solver_or_the_steps_of_its_plan(tmp_path):
    log(tmp_path, "one.json", [sample("a", 1)], solver=None)
    assert from_inspect(tmp_path)[1][0].harness == "system_message+generate"
    assert from_inspect(tmp_path, harness="v2")[1][0].harness == "v2"


def test_several_scorers_need_a_choice(tmp_path):
    scores = {"match": {"value": "C"}, "quality": {"value": 0.5}, "parts": {"value": {"x": 1}}}
    log(tmp_path, "one.json", [sample("a", 1, scores=scores)])
    with pytest.raises(ValueError, match=r"score=.*match, parts, quality"):
        from_inspect(tmp_path)
    assert from_inspect(tmp_path, score="match")[1][0].state_ok is True
    assert from_inspect(tmp_path, score="quality")[1][0].state_ok is False
    assert from_inspect(tmp_path, score="quality", passing=0.5)[1][0].state_ok is True
    with pytest.raises(ValueError, match="'parts' is not one number"):
        from_inspect(tmp_path, score="parts")


def test_message_ids_do_not_change_the_task(tmp_path):
    for n, folder in enumerate(("x", "y")):
        messages = [{"id": f"random {n}", "role": "user", "content": "hello"}]
        log(tmp_path / folder, "one.json", [sample("a", 1, input=messages)])
    x, y = (from_inspect(tmp_path / f)[0].tasks[0].input for f in ("x", "y"))
    assert x == y == {"input": [["user", "hello"]], "target": "42"}


def test_an_unfinished_inspect_log_is_named(tmp_path):
    with zipfile.ZipFile(tmp_path / "half.eval", "w") as z:
        z.writestr("_journal/start.json", "{}")
    with pytest.raises(ValueError, match=r"half.eval.*did not finish"):
        from_inspect(tmp_path)


# -- saving runs that were made elsewhere ---------------------------------------------------


def test_imported_runs_are_saved_and_compared_without_a_use_case(tmp_path):
    for name, reward in (("old", 0.0), ("new", 1.0)):
        for n in range(8):
            trial(tmp_path / "jobs" / name, f"t{n}", 1, reward=reward, **agent(name))
        save_run(*from_harbor(tmp_path / "jobs" / name), out=tmp_path / name)
    usecase = saved_usecase(tmp_path / "old")
    usecase.margin = 0.1
    runs = load_runs(usecase, tmp_path / "old", tmp_path / "new")
    assert compare(usecase, runs["old"], runs["new"]).decision == "adopt"
    with pytest.raises(ValueError, match="already holds"):
        save_run(*from_harbor(tmp_path / "jobs" / "old"), out=tmp_path / "old")


def test_imported_runs_may_lack_trials_but_not_tasks(tmp_path):
    trial(tmp_path / "jobs", "a", 1)
    trial(tmp_path / "jobs", "a", 2)
    trial(tmp_path / "jobs", "b", 1)
    save_run(*from_harbor(tmp_path / "jobs"), out=tmp_path / "saved")
    runs = load_runs(saved_usecase(tmp_path / "saved"), tmp_path / "saved")
    assert len(runs["codex"]) == 3
    path = tmp_path / "saved" / "episodes.jsonl"
    path.write_text("".join(x for x in path.read_text().splitlines(True) if '"b"' not in x))
    with pytest.raises(ValueError, match="no run of task 'b'"):
        load_runs(saved_usecase(tmp_path / "saved"), tmp_path / "saved")


def test_a_use_case_with_checks_of_its_own_is_not_restored_from_a_file(tmp_path):
    from helpers import task

    from heldfixed import Episode, UseCase, says

    usecase = UseCase("u", [task(says("hello"))])
    episodes = [Episode("t", "h", 0, reply="hello")]
    save_run(usecase, episodes, {"model": "m"}, out=tmp_path)
    assert load_runs(usecase, tmp_path)["h"][0].passed
    with pytest.raises(ValueError, match="use case"):
        saved_usecase(tmp_path)
