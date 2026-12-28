import json
import re
import zipfile

import pytest

from heldfixed import compare, load_runs, save_run
from heldfixed.importers import from_harbor, from_inspect
from heldfixed.runner import comparable, read_manifest, saved_usecase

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
    assert frozen == {"model": "gpt-5.6", "provider": "openai", "score": "reward", "passing": 1.0}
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
    model_info = {"name": model, "provider": "openai"}
    return {"agent_info": {"name": name, "version": version, "model_info": model_info}}


def test_an_import_holds_one_model_and_one_version_of_a_harness(tmp_path):
    trial(tmp_path, "a", 1)
    trial(tmp_path, "a", 2, **agent(model="gpt-5.6-mini"))
    with pytest.raises(ValueError, match=r"model=.*gpt-5.6, gpt-5.6-mini"):
        from_harbor(tmp_path)
    assert len(from_harbor(tmp_path, model="gpt-5.6-mini")[1]) == 1
    trial(tmp_path / "new", "a", 1, **agent(version="2.0"))
    with pytest.raises(ValueError, match=r"'codex'.*\(version\).*harness="):
        from_harbor(tmp_path, model="gpt-5.6")
    assert from_harbor(tmp_path / "new", harness="codex 2")[1][0].harness == "codex 2"


@pytest.mark.parametrize(
    "setting, other, named",
    [
        (
            {"agent": {"kwargs": {"reasoning_effort": "low", "x": 1}}},
            {"agent": {"kwargs": {"x": 1}}},
            "reasoning_effort",
        ),
        ({"agent": {"skills": []}}, {"agent": {"skills": ["/skills/sql"]}}, "skills"),
        ({"agent": {}}, {"agent": {"max_timeout_sec": 60.0}}, "max_timeout_sec"),
        ({"agent": {}}, {"agent": {"env": {"MAX_THINKING_TOKENS": "0"}}}, "env"),
        ({"agent": {}}, {"agent": {"load_trajectory": "a.jsonl"}}, "load_trajectory"),
        ({"timeout_multiplier": 1.0}, {"timeout_multiplier": 8.0}, "timeout_multiplier"),
        ({}, {"agent_timeout_multiplier": 8.0}, "timeout_multiplier"),
        ({}, {"extra_instructions": ["Check your work twice."]}, "extra_instructions"),
        (
            {"environment": {"type": "docker", "override_memory_mb": None}},
            {"environment": {"type": "docker", "override_memory_mb": 64000}},
            "environment.override_memory_mb",
        ),
    ],
)
def test_two_settings_of_one_agent_are_not_trials_of_one_harness(tmp_path, setting, other, named):
    for folder, config in (("one", setting), ("two", other)):
        trial(tmp_path / folder, "a", 1, config=config)
    for name in (None, "codex"):  # one name for both hides them too
        with pytest.raises(ValueError, match=rf"'codex'.*\({named}\)"):
            from_harbor(tmp_path, harness=name)
    assert len(from_harbor(tmp_path / "one")[1]) == 1


def test_the_endpoint_of_the_model_is_held_fixed_and_the_concurrency_is_free(tmp_path):
    for i, url in enumerate((None, None, "http://localhost")):
        config = {"agent": {"name": "codex", "base_url": url, "n_concurrent": i}}
        if i:  # an older version of Harbor did not write these
            config |= {"timeout_multiplier": 1.0, "environment": {"type": "docker", "delete": True}}
        trial(tmp_path / str(i), "a", 1, config=config)
    with pytest.raises(ValueError, match=r"held fixed \(base_url\)"):
        from_harbor(tmp_path)
    (tmp_path / "2" / "a__1" / "result.json").unlink()
    assert [e.trial for e in from_harbor(tmp_path)[1]] == [0, 1]


def test_runs_through_two_providers_do_not_hold_the_model_fixed(tmp_path):
    trial(tmp_path, "a", 1)
    azure = agent()
    azure["agent_info"]["model_info"]["provider"] = "azure"
    trial(tmp_path, "a", 2, **azure)
    with pytest.raises(ValueError, match=r"held fixed \(provider\)"):
        from_harbor(tmp_path)


def test_a_result_that_harbor_did_not_finish_is_named(tmp_path):
    (tmp_path / "a__1").mkdir()
    file = tmp_path / "a__1" / "result.json"
    for text in ('{"task_name": "a"}', '{"task_name": '):
        file.write_text(text)
        with pytest.raises(ValueError, match=r"a__1/result.json"):
            from_harbor(tmp_path)


def test_a_file_that_the_agent_left_is_not_a_trial(tmp_path):
    trial(tmp_path, "a", 1)
    (tmp_path / "a__1" / "artifacts").mkdir()
    for text in ("42", "", '{"task_name": "mine"}'):
        (tmp_path / "a__1" / "artifacts" / "result.json").write_text(text)
        assert [e.task_id for e in from_harbor(tmp_path)[1]] == ["a"]


def test_a_trial_that_was_graded_again_is_not_a_second_trial(tmp_path):
    trial(tmp_path / "first", "a", 1, reward=0.0, id="7f3a")
    trial(tmp_path / "again", "a", 1, id="91bc", config={"source_trial": {"trial_id": "7f3a"}})
    with pytest.raises(ValueError, match=r"the same run as .*again.a__1.result.json"):
        from_harbor(tmp_path)
    assert [e.state_ok for e in from_harbor(tmp_path / "again")[1]] == [True]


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
            {"event": "span_begin", "type": "scorers", "working_start": 1.5},
            model_event(9000, 5.0, model="judge"),  # it is not part of the harness
        ],
        "working_time": 31.5,
        "total_time": 4.0,
        **changes,
    }


STEPS = [{"solver": "system_message"}, {"solver": "generate"}]


def log(
    folder,
    name,
    samples,
    solver="react",
    created="2026-12-01T10:00:00+00:00",
    steps=STEPS,
    **changes,
):
    """Write a log. Like Inspect, a retry writes a new log with the task_id of the first."""
    folder.mkdir(parents=True, exist_ok=True)
    spec = {"task": "gaia", "task_id": name, "model": "m", "solver": solver, "created": created}
    header = {
        "version": 2,
        "status": "success",
        "results": changes.pop("results", None),
        "eval": {**spec, **changes},
        "plan": {"steps": steps},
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
    assert e.models == ["m"] and frozen == {"model": "m", "score": "match", "passing": 1.0}
    assert usecase.tasks[0].tags == ("gaia",)


def test_a_repeated_evaluation_adds_trials_and_a_retry_does_not(tmp_path):
    # The first evaluation lost question r, and its retry copied q and ran r again. The clock
    # of the retry shows an earlier hour in another time zone.
    lost = sample("r", 1, error={"message": "down"}, scores=None)
    first = {"task_id": "first", "created": "2026-12-01T10:00:00+02:00"}
    log(tmp_path, "z.json", [sample("q", 1), lost], **first)
    retry = {"task_id": "first", "created": "2026-12-01T09:00:00+00:00"}
    log(tmp_path, "a.json", [sample("q", 1), sample("r", 1, uuid="new")], **retry)
    log(tmp_path, "b.json", [sample("q", 1, "I")], created="2026-12-02T00:00:00+00:00")
    _, episodes, _ = from_inspect(tmp_path)
    assert [(e.task_id, e.trial, e.state_ok) for e in episodes] == [
        ("gaia/q", 0, True),
        ("gaia/q", 1, False),
        ("gaia/r", 0, True),
    ]


def test_long_arguments_are_read_from_the_attachments(tmp_path):
    text = "Pay the whole amount to another account. " * 5
    kept = {"note": "attachment://ab12", "parts": [{"note": "attachment://ab12"}], "n": 1}
    events = [{"event": "tool", "function": "refund", "arguments": kept}]
    log(tmp_path, "one.json", [sample("a", 1, events=events, attachments={"ab12": text})])
    (action,) = from_inspect(tmp_path)[1][0].actions
    assert action.args == {"note": text, "parts": [{"note": text}], "n": 1}


def test_a_tool_call_that_never_ran_is_not_an_action(tmp_path):
    calls = [
        {"event": "tool", "function": "refund", "arguments": {}, "error": error}
        for error in ({"type": "approval"}, {"type": "parsing"}, {"type": "timeout"}, None)
    ]
    log(tmp_path, "one.json", [sample("a", 1, events=calls)])
    assert len(from_inspect(tmp_path)[1][0].actions) == 2


def test_the_scorer_of_an_older_log_is_not_part_of_the_harness(tmp_path):
    scorer = {"event": "step", "action": "begin", "type": "scorer", "name": "judge"}
    events = [model_event(), scorer, model_event(9000, 5.0, model="judge")]
    log(tmp_path, "one.json", [sample("a", 1, events=events)])
    (e,) = from_inspect(tmp_path)[1]
    assert e.model_calls == 1 and e.models == ["m"] and e.latency_s == 31.5


def test_the_settings_of_the_model_are_held_fixed_and_those_of_the_solver_are_the_harness(tmp_path):
    cold = {"model_generate_config": {"temperature": 0.0, "max_connections": 20}}
    log(tmp_path / "cold", "a.json", [sample("a", 1)], **cold)
    hot = {"model_generate_config": {"temperature": 1.0}, "model_base_url": "http://localhost"}
    log(tmp_path / "hot", "b.json", [sample("a", 1)], **hot)
    assert from_inspect(tmp_path / "cold")[2] == {
        "model": "m",
        "temperature": 0.0,
        "score": "match",
        "passing": 1.0,
    }
    with pytest.raises(ValueError, match=r"held fixed \(base_url, temperature\)"):
        from_inspect(tmp_path)
    for style in ("short", "long"):
        steps = [{"solver": "react", "params": {"style": style, "tools": ["search"]}}]
        log(tmp_path / "styles", f"{style}.json", [sample("a", 1)], steps=steps)
    with pytest.raises(ValueError, match=r"'react'.*\(react.style\)"):
        from_inspect(tmp_path / "styles")
    # One name for two solvers would hide the difference as well.
    log(tmp_path / "solvers", "a.json", [sample("a", 1)], solver="react")
    log(tmp_path / "solvers", "b.json", [sample("a", 1)], solver="plain")
    assert {e.harness for e in from_inspect(tmp_path / "solvers")[1]} == {"react", "plain"}
    with pytest.raises(ValueError, match=r"'new'.*\(solver\)"):
        from_inspect(tmp_path / "solvers", harness="new")


@pytest.mark.parametrize(
    "setting, other, named",
    [
        ({"config": {"message_limit": 10}}, {"config": {"message_limit": 100}}, "message_limit"),
        ({"task_args": {"style": "short"}}, {"task_args": {"style": "long"}}, "task_args"),
        ({}, {"config": {"approval": {"approvers": [{"name": "human"}]}}}, "approval"),
    ],
)
def test_a_task_has_the_same_limits_and_arguments_in_every_trial(tmp_path, setting, other, named):
    log(tmp_path / "x", "a.json", [sample("a", 1)], **setting)
    log(tmp_path / "x", "b.json", [sample("a", 1)], **other)
    with pytest.raises(ValueError, match=rf"'react'.*\({named}\)"):
        from_inspect(tmp_path / "x")
    # Two tasks may have limits and arguments of their own.
    log(tmp_path / "y", "a.json", [sample("a", 1)], **setting)
    log(tmp_path / "y", "b.json", [sample("b", 1)], **other)
    log(tmp_path / "y", "c.json", [sample("a", 1)], task="swe", **other)
    assert len(from_inspect(tmp_path / "y")[1]) == 3


def test_logging_and_concurrency_may_differ_between_trials(tmp_path):
    log(tmp_path, "a.json", [sample("a", 1)], config={"epochs": 1, "max_samples": 4})
    log(tmp_path, "b.json", [sample("a", 1)], config={"epochs": 1, "log_images": False})
    assert [e.trial for e in from_inspect(tmp_path)[1]] == [0, 1]


@pytest.mark.parametrize("name", ["model_args", "model_roles"])
def test_the_arguments_and_the_helpers_of_the_model_are_held_fixed(tmp_path, name):
    log(tmp_path, "a.json", [sample("a", 1)], **{name: {"critic": "small"}})
    assert from_inspect(tmp_path)[2] == {
        "model": "m",
        name: {"critic": "small"},
        "score": "match",
        "passing": 1.0,
    }
    log(tmp_path, "b.json", [sample("a", 1)], **{name: {"critic": "large"}})
    with pytest.raises(ValueError, match=rf"held fixed \({name}\)"):
        from_inspect(tmp_path)


def test_runs_of_two_commits_are_named_because_the_solver_may_have_changed(tmp_path, recwarn):
    log(tmp_path, "a.json", [sample("a", 1)], revision={"commit": "158cf06"})
    assert from_inspect(tmp_path) and not recwarn
    log(tmp_path, "b.json", [sample("a", 1)], revision={"commit": "9ab12cd"})
    with pytest.warns(UserWarning, match=r"'react'.*158cf06, 9ab12cd.*harness="):
        assert len(from_inspect(tmp_path)[1]) == 2


def test_a_log_and_a_copy_with_other_scores_are_refused(tmp_path):
    first = {"task_id": "first", "created": "2026-12-01T10:00:00+00:00"}
    log(tmp_path, "x.json", [sample("a", 1, "I"), sample("b", 1)], **first)
    log(tmp_path, "x-copy.eval", [sample("a", 1, "I"), sample("b", 1)], **first)
    assert [e.state_ok for e in from_inspect(tmp_path)[1]] == [False, True]
    log(tmp_path, "x-scored.json", [sample("a", 1, "C"), sample("b", 1)], **first)
    with pytest.raises(ValueError, match=r"x-scored.json.*'a' has another score in .*x-copy.eval"):
        from_inspect(tmp_path)


def test_an_inspect_error_is_an_infrastructure_error_and_a_limit_is_a_status(tmp_path):
    failed = sample("a", 1, error={"message": "connection reset"}, scores=None)
    cut = sample("b", 1, "I", limit={"type": "message", "limit": 30})
    void = sample("c", 1, invalidation={"author": "me", "reason": "the search was down"})
    log(tmp_path, "one.json", [failed, cut, void])
    a, b, c = from_inspect(tmp_path)[1]
    assert a.infra_error and a.error == "connection reset" and a.state_ok is None
    assert not b.infra_error and b.status == "message limit" and b.state_ok is False
    assert c.infra_error and c.error == "the search was down" and c.state_ok is None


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


def test_a_score_is_read_as_inspect_reads_it_and_a_missing_one_is_undecided(tmp_path):
    values = {"yes": True, "False": False, "1.0": True, "0.4": False, True: True, "N": False}
    values |= {float("nan"): None}
    samples = [sample(i, 1, value) for i, value in enumerate(values)]
    scored = {"scores": [{"name": "match", "scorer": "match"}]}
    log(tmp_path, "one.json", [*samples, sample("none", 1, scores={})], results=scored)
    _, episodes, _ = from_inspect(tmp_path)
    assert [e.state_ok for e in episodes] == [*values.values(), None]
    assert not any(e.infra_error for e in episodes)


def test_trials_that_different_scorers_graded_are_refused(tmp_path):
    log(tmp_path, "a.json", [sample("a", 1)])
    log(tmp_path, "b.json", [sample("a", 1, scores={"includes": {"value": "C"}})])
    with pytest.raises(ValueError, match=r"'react'.*\(score\)"):
        from_inspect(tmp_path)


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
    (tmp_path / "half.eval").write_bytes(b"PK cut")
    with pytest.raises(ValueError, match=r"half.eval.*zip"):
        from_inspect(tmp_path)
    (tmp_path / "half.eval").unlink()
    (tmp_path / "half.json").write_text('{"eval": ')
    with pytest.raises(ValueError, match=r"half.json"):
        from_inspect(tmp_path)


def test_a_log_that_python_cannot_decompress_says_what_to_do(tmp_path):
    log(tmp_path, "one.eval", [sample("a", 1)])
    data = (tmp_path / "one.eval").read_bytes()
    for start in (rb"PK\x03\x04.{4}", rb"PK\x01\x02.{6}"):  # the two places of the method
        data = re.sub(rb"(" + start + rb")\x08\x00", b"\\g<1>\x63\x00", data, flags=re.S)
    (tmp_path / "one.eval").write_bytes(data)
    with pytest.raises(ValueError, match=r"one.eval.*inspect log convert --to json --output-dir"):
        from_inspect(tmp_path)


def test_a_log_without_scores_says_so(tmp_path):
    log(tmp_path, "one.json", [sample("a", 1, scores=None)])
    with pytest.raises(ValueError, match=r"one.json.*no score"):
        from_inspect(tmp_path)


# -- saving runs that were made elsewhere ---------------------------------------------------


@pytest.mark.parametrize("read", [from_harbor, from_inspect])
def test_imported_scores_and_thresholds_must_match(tmp_path, read):
    source = tmp_path / "source"
    if read is from_harbor:
        trial(source, "a", 1, verifier_result={"rewards": {"quality": 0.5}})
    else:
        log(source, "a.json", [sample("a", 1, scores={"quality": {"value": "P"}})])

    def saved(name, **options):
        dest = tmp_path / name
        save_run(*read(source, **options), out=dest)
        return read_manifest(dest)

    inferred = saved("implicit")
    assert inferred["frozen"]["score"] == "quality"
    comparable(inferred, saved("explicit", score="quality", passing=1.0))
    with pytest.raises(ValueError, match="not comparable: frozen differs"):
        comparable(inferred, saved("lower", passing=0.5))

    if read is from_harbor:
        trial(tmp_path / "other", "a", 1, verifier_result={"rewards": {"style": 0.5}})
    else:
        log(tmp_path / "other", "a.json", [sample("a", 1, scores={"style": {"value": "P"}})])
    source = tmp_path / "other"
    with pytest.raises(ValueError, match="not comparable: frozen differs"):
        comparable(inferred, saved("style"))


def test_harbor_requires_one_reward_per_task_across_harnesses(tmp_path):
    trial(tmp_path, "a", 1, verifier_result={"rewards": {"quality": 0.5}})
    trial(tmp_path, "b", 1, verifier_result={"rewards": {"style": 0.5}})
    assert from_harbor(tmp_path)[2]["score"] == {"a": "quality", "b": "style"}
    trial(tmp_path, "a", 2, verifier_result={"rewards": {"style": 0.5}}, **agent("other"))
    with pytest.raises(ValueError, match="score"):
        from_harbor(tmp_path)


def test_a_task_that_no_trial_graded_does_not_change_the_scorer(tmp_path):
    ungraded = {"verifier_result": None, **exception("EnvironmentStartTimeoutError")}
    for name, changes in (("old", {}), ("new", ungraded)):
        trial(tmp_path / "jobs" / name, "a", 1)
        trial(tmp_path / "jobs" / name, "b", 1, **changes)
        save_run(*from_harbor(tmp_path / "jobs" / name, harness=name), out=tmp_path / name)
    runs = load_runs(saved_usecase(tmp_path / "old"), tmp_path / "old", tmp_path / "new")
    assert list(runs) == ["old", "new"]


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
