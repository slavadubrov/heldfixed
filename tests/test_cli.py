import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from helpers import REFUND, task

from heldfixed import Episode, UseCase, did, run, save_run, says, state
from heldfixed.cli import main
from heldfixed.runner import EPISODES

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The saved runs of the example: three harnesses, sixteen tasks, six trials."""
    sys.path.insert(0, str(EXAMPLES))
    import refund_desk

    out = tmp_path_factory.mktemp("runs")
    run(
        refund_desk.USECASE,
        refund_desk.HARNESSES,
        trials=6,
        frozen={"model": "simulated"},
        out=out,
    )
    return str(out)


USECASE = ["--usecase", "refund_desk:USECASE"]


def test_a_reader_that_stops_early_is_no_error(runs):
    # As in: heldfixed digest runs/today --usecase my_tasks | head -3
    read, write = os.pipe()
    os.close(read)
    command = [sys.executable, "-m", "heldfixed.cli", "digest", runs, *USECASE]
    done = subprocess.run(command, stdout=write, stderr=subprocess.PIPE, cwd=EXAMPLES)
    os.close(write)
    assert done.stderr == b"" and done.returncode == 1


def call(capsys, *args):
    """The exit code and the output of a command."""
    code = main(list(args))
    return code, capsys.readouterr().out


def test_summarize_prints_a_row_per_harness(runs, capsys):
    code, out = call(capsys, "summarize", runs, *USECASE)
    assert code == 0 and out.count("\n| ") == 3 and "| agent | 0." in out
    assert "agent misses the bar: violations" in out and "guarded misses" not in out
    code, out = call(capsys, "summarize", runs, *USECASE, "--by-tag")
    assert "| question | 3 |" in out


def test_summarize_can_fail_a_build_that_misses_the_bar(runs, capsys):
    assert call(capsys, "summarize", runs, *USECASE, "--gate")[0] == 10


def test_summaries_come_as_json(runs, capsys):
    _, out = call(capsys, "summarize", runs, *USECASE, "--json")
    data = json.loads(out)
    assert set(data) == {"agent", "guarded", "workflow"}
    assert data["guarded"]["violations"] == 0 and data["agent"]["missed"][0].startswith("viol")


def test_compare_exits_with_its_decision(runs, capsys):
    pair = ["--base", "agent", "--candidate", "guarded"]
    code, out = call(capsys, "compare", runs, *USECASE, *pair)
    assert code == 0 and out.startswith("**guarded** against **agent** on 16 tasks: **adopt**")
    code, out = call(capsys, "compare", runs, *USECASE, "--base", "guarded", "--candidate", "agent")
    assert code == 10 and "**reject**" in out
    pair = ["--base", "guarded", "--candidate", "workflow"]
    code, out = call(capsys, "compare", runs, *USECASE, *pair, "--json")
    data = json.loads(out)
    assert code == 11 and data["decision"] == "inconclusive"
    success = [s["success"] for s in data["summaries"].values()]
    assert data["deltas"]["success"][0] == pytest.approx(success[1] - success[0])


def test_compare_takes_an_objective_and_a_margin(runs, capsys):
    pair = ["--base", "guarded", "--candidate", "workflow"]
    _, out = call(
        capsys, "compare", runs, *USECASE, *pair, "--step", "--objective", "cost_per_task"
    )
    assert "success may be lower by more than 0.2" in out
    _, out = call(
        capsys,
        *("compare", runs, *USECASE, *pair, "--margin", "0.6"),
        *("--step", "--objective", "cost_per_task"),
    )
    assert "cost_per_task is lower" in out


def test_summarize_uses_one_k_for_all_harnesses(tmp_path, capsys):
    uc = UseCase("u", [task(state(), id=t) for t in "ab"])
    for name, trials in (("old", 4), ("new", 2)):
        episodes = [Episode(t, name, i, state_ok=True) for t in "ab" for i in range(trials)]
        save_run(uc, episodes, {"model": "m"}, tmp_path / name)
    _, out = call(capsys, "summarize", str(tmp_path / "old"), str(tmp_path / "new"))
    assert out.count("k=2") == 2


def test_the_output_is_utf_8_wherever_it_goes(runs, monkeypatch):
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    uc = UseCase("u", [task(says("да"))])
    monkeypatch.setitem(sys.modules, "russian_usecase", SimpleNamespace(USECASE=uc))
    grades = uc.grade([Episode("t", "h", reply="half \ud83d of an emoji")])  # a model wrote it
    monkeypatch.setattr("heldfixed.cli.load_runs", lambda *a: {"h": grades})
    main(["digest", runs, "--usecase", "russian_usecase"])
    out.flush()
    printed = out.buffer.getvalue().decode()
    assert "да" in printed and "half \\ud83d of an emoji" in printed


def test_rank_lists_the_places(runs, capsys):
    code, out = call(capsys, "rank", runs, *USECASE, "--metric", "cost_per_task")
    assert code == 0 and "| 1 | workflow |" in out
    _, out = call(capsys, "rank", runs, *USECASE, "--json")
    assert {row["harness"] for row in json.loads(out)} == {"agent", "guarded", "workflow"}


def test_the_figures_and_the_digest_go_to_standard_output(runs, capsys):
    assert call(capsys, "frontier", runs, *USECASE, "--x", "latency_p95")[1].startswith("<svg")
    assert call(capsys, "failures", runs, *USECASE, "--by", "runs")[1].startswith("<svg")
    out = call(capsys, "digest", runs, *USECASE)[1]
    assert out.count("\n# ") == 2 and "## question-window: 0 of 6 runs passed" in out


def test_a_custom_metric_can_be_lower_is_better(tmp_path, capsys, monkeypatch):
    uc = UseCase(
        "u", [task(did("refund"))], metrics={"tool calls": lambda gs: gs[0].episode.extra["n"]}
    )
    monkeypatch.setitem(sys.modules, "steps_usecase", SimpleNamespace(USECASE=uc))

    def adapter(n):
        return lambda tasks, trial: [Episode("t", actions=[REFUND], extra={"n": n})]

    run(
        uc,
        {"busy": adapter(9.0), "lean": adapter(1.0)},
        trials=1,
        frozen={"model": "m"},
        out=tmp_path,
    )
    args = ["frontier", str(tmp_path), "--usecase", "steps_usecase", "--x", "tool calls"]
    _, out = call(capsys, *args, "--lower", "tool calls")
    assert (
        out.count(">lean</text>") == 1 and 'class="halo hot"' in out and 'class="halo off"' in out
    )


def test_lint_fails_on_errors_only(runs, capsys, monkeypatch):
    code, out = call(capsys, "lint", *USECASE)
    assert code == 0 and out == "No findings.\n"
    code, out = call(capsys, "lint", runs, *USECASE)
    assert code == 0 and "warning always-passes: " in out and "refund-" in out
    bad = UseCase("u", [task(says(""), id="empty")])
    monkeypatch.setitem(sys.modules, "bad_usecase", SimpleNamespace(USECASE=bad))
    code, out = call(capsys, "lint", "--usecase", "bad_usecase", "--json")
    assert code == 1
    assert [f["rule"] for f in json.loads(out)] == ["empty-passes", "few-tasks"]


def test_plan_shows_the_tasks_a_difference_needs(runs, capsys):
    code, out = call(capsys, "plan", "--difference", "0.1", "--trials", "3", "10")
    assert code == 0 and "| 3 | 108 | 324 |" in out and "| 10 | 86 | 860 |" in out
    _, out = call(capsys, "plan", "--difference", "0.1", *USECASE)
    assert "| 3 | 108 | 324 | 0.48 |" in out and "Shown by the 16 tasks of 'dev'" in out
    assert "support a margin of 0.171 or more" in out
    _, out = call(capsys, "plan", runs, *USECASE, "--difference", "0.1")
    assert "Two runs of one harness end differently on" in out


def test_plan_uses_what_a_small_pilot_shows(tmp_path, capsys):
    # One run per task, and one harness lost the run of a task to its provider.
    episodes = [
        Episode(f"t{i}", name, state_ok=i % 2 == 0, infra_error=(name, i) == ("b", 3))
        for name in "ab"
        for i in range(8)
    ]
    usecase = UseCase("u", [task(state(), id=f"t{i}") for i in range(8)])
    save_run(usecase, episodes, {"model": "m"}, tmp_path / "pilot")
    code, out = call(
        capsys, "plan", str(tmp_path / "pilot"), "--infra", "drop", "--difference", "0.3"
    )
    assert code == 0 and "| 3 | 28 | 84 |" in out
    assert "Two runs of one harness" not in out and "the two harnesses end differently" in out


def test_import_saves_runs_that_need_no_use_case(tmp_path, capsys):
    from test_importers import agent, trial

    for name, reward in (("old", 0.0), ("new", 1.0)):
        for n in range(8):
            trial(tmp_path / "jobs" / name, f"t{n}", 1, reward=reward, **agent("codex"))
        source, out = str(tmp_path / "jobs" / name), str(tmp_path / name)
        code, text = call(capsys, "import", "harbor", source, "--out", out, "--harness", name)
        assert code == 0 and "8 runs of 8 tasks" in text
    old, new = str(tmp_path / "old"), str(tmp_path / "new")
    code, out = call(capsys, "compare", old, new, "--base", "old", "--candidate", "new")
    assert code == 0 and "**adopt**" in out
    assert "success" in call(capsys, "summarize", old, new)[1].lower()


@pytest.mark.parametrize(
    "args, message",
    [
        (["summarize", "missing", *USECASE], "no run at missing"),
        (["summarize", "RUNS"], "use case"),
        (["compare", "RUNS", *USECASE, "--base", "agent", "--candidate", "x"], "agent, guarded"),
        (["summarize", "RUNS", "--usecase", "no_such_module"], "no_such_module"),
        (["summarize", "RUNS", "--usecase", "./refund_desk.py"], "module:NAME"),
        (["digest", "RUNS", *USECASE, "--samples", "-1"], "samples"),
        (["summarize", "RUNS", "--usecase", "refund_desk:Desk"], "not a UseCase"),
        (["frontier", "RUNS", *USECASE, "--x", "speed"], "no harness has both"),
        (["lint"], "lint needs"),
    ],
)
def test_a_mistake_is_one_line_and_exit_code_1(runs, args, message):
    with pytest.raises(SystemExit) as caught:
        main([runs if a == "RUNS" else a for a in args])
    text = str(caught.value)
    assert text.startswith("heldfixed: ") and message in text and "\n" not in text


def test_an_unfinished_run_is_refused(runs, tmp_path):
    text = (Path(runs) / "manifest.json").read_text()
    manifest = json.loads(text)
    del manifest["finished"]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / EPISODES).write_text((Path(runs) / EPISODES).read_text())
    with pytest.raises(SystemExit, match="did not finish"):
        main(["summarize", str(tmp_path), *USECASE])


def test_the_version_is_the_one_of_the_package(capsys):
    from importlib.metadata import version

    with pytest.raises(SystemExit) as caught:
        main(["--version"])
    assert caught.value.code == 0 and version("heldfixed") in capsys.readouterr().out
