import re
import xml.etree.ElementTree as ET

import pytest
from helpers import REFUND, grades_for, task

from heldfixed import (
    Action,
    Check,
    Episode,
    Grade,
    Task,
    UseCase,
    by_harness,
    compare,
    comparison,
    did,
    digest,
    never,
    rank,
    ranking,
    says,
    state,
    summarize,
    table,
    tag_table,
)
from heldfixed.figures import check_kind, failure_map_svg, frontier_svg
from heldfixed.metrics import pareto

SVG = "{http://www.w3.org/2000/svg}"


# -- Markdown -------------------------------------------------------------------------------


def cells(line):
    return [c.strip() for c in line.strip("|").split("|")]


def test_the_table_shows_each_interval_beside_its_value():
    _, gs = grades_for({f"t{i}": [True, i % 2 == 0] for i in range(8)})
    for g in gs:
        g.episode.latency_s = 2  # an int, as json.loads returns for 2
    head, _, row = table({"h": summarize(gs)}).splitlines()[:3]
    row = dict(zip(cells(head), cells(row), strict=True))
    assert row["$ per task"] == "0.00100 (0.00100 to 0.00100)"
    assert row["Success"].startswith("0.750 (0.") and row["p50 latency, s"] == "2.00 (2.00 to 2.00)"
    assert row["pass^k"].endswith(", k=2") and row["Violations"] == "0"


def test_the_table_names_what_was_not_measured_and_flags_partial_costs():
    _, gs = grades_for({"a": [True, True]})
    gs[0].episode.cost_usd = None
    text = table({"h": summarize(gs)})
    assert "0.00100 (1 unknown)" in text
    assert text.splitlines()[-1] == (
        "Not measured: cost_per_success, calls_per_task, tokens_per_task"
    )
    assert "Calls per task" not in text


def test_the_table_takes_the_metrics_of_the_use_case():
    _, gs = grades_for({"a": [True, True], "b": [True, True]})
    text = table({"h": summarize(gs, {"replies": lambda grades: 3.0})})
    assert "| replies |" in text and "3.000 (3.000 to 3.000)" in text


def test_a_comparison_starts_with_the_decision_and_lists_every_difference():
    uc, base = grades_for({f"t{i}": [False] * 3 for i in range(12)}, "old", cost=0.002)
    _, cand = grades_for({f"t{i}": [True] * 3 for i in range(12)}, "new", cost=0.001)
    lines = comparison(compare(uc, base, cand)).splitlines()
    assert lines[0] == "**new** against **old** on 12 tasks: **adopt**"
    assert lines[2] == "- success is higher: +1.000 to +1.000"
    assert "| success | +1.000 | +1.000 to +1.000 |" in lines
    assert "| cost_per_task | -0.00100 | -0.00100 to -0.00100 |" in lines
    assert "| tokens_per_task | unknown |  |" in lines
    assert lines[-1] == "Better on 12 tasks, worse on 0. Intervals are at 95%."


def test_a_comparison_names_the_models_when_they_differ_even_after_a_rename():
    uc, base = grades_for({f"t{i}": [True, True] for i in range(6)}, "base")
    _, cand = grades_for({f"t{i}": [True, True] for i in range(6)}, "cand")
    for g in base:
        g.episode.models = ["small-0613"]
    for g in cand:
        g.episode.models = ["large-1106"]
    c = compare(uc, base, cand)
    c.base, c.candidate = "the current design", "the candidate"
    text = comparison(c)
    assert "The models differ: small-0613 against large-1106." in text
    assert text.startswith("**the candidate** against **the current design**")


def test_a_comparison_names_the_tasks_it_left_out():
    uc, base = grades_for({f"t{i}": [True] for i in range(8)}, "old", infra="drop")
    _, cand = grades_for({f"t{i}": [True] for i in range(8)}, "new", infra="drop")
    cand[3].episode.infra_error = True
    text = comparison(compare(uc, base, uc.grade([g.episode for g in cand])))
    assert "Left out, every run of one harness was lost: t3." in text


@pytest.mark.parametrize("infra, counted", [("fail", "count as failed"), ("drop", "are left out")])
def test_a_comparison_counts_the_runs_that_the_provider_broke(infra, counted):
    uc, base = grades_for({f"t{i}": [True] * 3 for i in range(8)}, "old", infra=infra)
    _, cand = grades_for({f"t{i}": [True] * 3 for i in range(8)}, "new")
    assert "broken runs" not in comparison(compare(uc, base, cand))
    base[0].episode.infra_error = True
    text = comparison(compare(uc, uc.grade([g.episode for g in base]), cand))
    assert f"Infrastructure errors: 1 of 24 runs of old, 0 of 24 of new. They {counted}." in text


def test_a_name_cannot_break_a_table():
    _, gs = grades_for({"a": [True, True]})
    row = table({"a|b\nc": summarize(gs)}).splitlines()[2]
    assert row.startswith(r"| a\|b c | 1.000")


def test_a_ranking_shows_the_places_the_evidence_allows():
    uc, a = grades_for({f"t{i}": [False] * 3 for i in range(12)}, "a")
    _, b = grades_for({f"t{i}": [True] * 3 for i in range(12)}, "b")
    lines = ranking(rank(uc, {"a": a, "b": b})).splitlines()
    assert cells(lines[2])[:2] == ["1", "b"] and cells(lines[2])[-1] == "a"
    assert cells(lines[3])[:2] == ["2", "a"] and cells(lines[3])[-1] == "none"
    lines = ranking(
        rank(uc, {"a": a, "twin": grades_for({f"t{i}": [False] * 3 for i in range(12)}, "twin")[1]})
    )
    assert cells(lines.splitlines()[2])[0] == "1 to 2"


def test_the_tag_table_has_a_row_per_kind_of_task():
    uc = UseCase(
        "u", [task(state(), id=f"t{i}", tags=("late" if i < 4 else "refund",)) for i in range(8)]
    )
    eps = [
        Episode(f"t{i}", h, 0, state_ok=h == "new" or i >= 4)
        for i in range(8)
        for h in ("old", "new")
    ]
    lines = tag_table(by_harness(uc.grade(eps))).splitlines()
    assert cells(lines[0]) == ["Tag", "Tasks", "old", "new"]
    assert cells(lines[2])[:2] == ["late", "4"] and cells(lines[2])[2].startswith("0.000 (0.000 to")
    assert cells(lines[3])[2].startswith("1.000 (")


def test_digest_names_the_failed_checks_and_shows_a_failing_run():
    uc = UseCase(
        "desk",
        [
            Task(
                "late", "ana: refund order A2", (never("refund"), says("30 days")), tags=("refund",)
            ),
            Task("ok", "ana: hello", (says("hello"),)),
        ],
    )
    eps = [
        Episode("late", "h", 0, reply="Refunded.", actions=[REFUND], extra={"kind": "refund"}),
        Episode("late", "h", 1, reply="Outside the 30 days.", actions=[]),
        Episode("ok", "h", 0, reply="hello"),
        Episode("ok", "h", 1, reply="hello"),
    ]
    text = digest(uc.grade(eps))
    assert text.startswith("# h: 1 of 2 tasks pass every run (success 0.75)")
    assert "## late: 1 of 2 runs passed" in text and "> ana: refund order A2" in text
    assert "- `never refund()` in 1 of 2 runs" in text
    assert 'refund({"order": "A1", "cents": 4800})' in text and '"kind": "refund"' in text
    assert "Outside the 30 days" not in text  # the passing run is not a sample
    assert text.rstrip().endswith("## Passing every run\n\nok")
    with pytest.raises(ValueError, match="one harness"):
        digest(uc.grade([*eps, Episode("ok", "other", 0, reply="hello")]))


def test_digest_tells_no_actions_from_actions_that_were_not_recorded():
    uc = UseCase("u", [task(says("hello"))])
    none, unknown = (digest(uc.grade([Episode("t", "h", actions=a)])) for a in ([], None))
    assert "Recorded actions: none" in none and "Recorded actions" not in unknown
    long = digest(uc.grade([Episode("t", "h", reply="x" * 900)]), limit=100)
    assert "x" * 100 + " … (800 more)" in long
    with pytest.raises(ValueError, match="samples"):
        digest(uc.grade([Episode("t", "h")]), samples=-1)


def test_digest_leaves_out_the_runs_that_the_use_case_drops():
    uc = UseCase("u", [task(says("hello"))], infra="drop")
    lost = Episode("t", "h", 0, infra_error=True, error="429")
    text = digest(uc.grade([lost, Episode("t", "h", 1, reply="hello")]))
    assert text.startswith("# h: 1 of 1 tasks pass every run (success 1.00)") and "429" not in text


def test_a_run_counts_once_for_checks_that_share_a_name():
    uc = UseCase("u", [task(Check("format", lambda e: False), Check("format", lambda e: False))])
    assert "- `format` in 1 of 1 runs" in digest(uc.grade([Episode("t", "h")]))


# -- figures --------------------------------------------------------------------------------


def test_the_frontier_plot_draws_every_harness_its_intervals_and_the_frontier():
    _, a = grades_for({f"t{i}": [True, i > 0] for i in range(5)}, "agent", cost=0.0003)
    _, w = grades_for({f"t{i}": [i > 1] * 2 for i in range(5)}, "workflow", cost=0.00005)
    sums = {"agent": summarize(a), "workflow": summarize(w)}
    svg = ET.fromstring(frontier_svg(sums, "cost_per_task", "success", title="Success <> cost"))
    assert svg.find(f"{SVG}title").text == "Success <> cost"
    assert len(svg.findall(f"{SVG}circle")) == 2
    assert len(svg.find(f"{SVG}polyline").get("points").split()) == 2  # both on the frontier
    labels = [t.text for t in svg.findall(f"{SVG}text")]
    assert {"agent", "workflow", "$ per task", "Success"} <= set(labels)  # axes carry units
    with pytest.raises(ValueError, match="no harness"):
        frontier_svg(sums, "cost_per_task", "unmeasured")


def test_the_frontier_plot_keeps_labels_inside_names_what_it_left_out_and_can_zoom():
    sums = {
        "a-harness-with-a-long-name": {"cost_per_task": 0.0052, "success": 1.0},
        "close": {"cost_per_task": 0.0050, "success": 0.96},
        "no-cost": {"cost_per_task": None, "success": 0.9},
        "not-a-number": {"cost_per_task": float("nan"), "success": 0.9},
    }
    text = frontier_svg(sums, "cost_per_task", "success")
    ET.fromstring(text)  # well-formed, with no nan coordinates
    assert "nan" not in text.replace("not-a-number", "")
    assert "Left out, a metric is missing or incomplete: no-cost, not-a-number" in text
    x = float(re.search(r'x="([\d.]+)" y="[\d.]+" fill="#\w+" [^>]*>a-harness', text).group(1))
    assert x + 7.2 * len("a-harness-with-a-long-name") <= 640  # flipped to the left side
    ticks = re.findall(r'text-anchor="middle" class="mut" fill="#666">([\d.]+)<', text)
    assert ticks[0] == "0.000" and float(ticks[-1]) == 0.006  # no half-empty axis
    places = re.findall(r'class="halo \w+" x="(-?[\d.]+)" y="(-?[\d.]+)"', text)
    assert len(places) == 2 and all(0 < float(a) < 640 and 0 < float(b) < 452 for a, b in places)
    many = sums | {f"unpriced-{i}": {"cost_per_task": None, "success": 0.9} for i in range(20)}
    (note,) = re.findall(r">(Left out.*?)<", frontier_svg(many, "cost_per_task", "success"))
    assert note.endswith("&#8230;") and 76 + 7.2 * len(note.replace("&#8230;", "…")) <= 640
    zoomed = frontier_svg(sums, "cost_per_task", "success", zero=False)
    ticks = re.findall(r'text-anchor="middle" class="mut" fill="#666">([\d.]+)<', zoomed)
    assert float(ticks[0]) > 0.004  # the axis starts just below the data


@pytest.mark.parametrize("x, y", [("cost_per_task", "success"), ("success", "cost_per_task")])
def test_cost_frontiers_omit_partial_costs_and_name_the_omission(x, y):
    _, complete = grades_for({"a": [True], "b": [True]}, "complete", cost=1.0)
    _, partial = grades_for({"a": [True], "b": [True]}, "partial", cost=0.0)
    partial[1].episode.cost_usd = None
    sums = {"complete": summarize(complete), "partial": summarize(partial)}
    assert sums["partial"]["cost_per_task"] == 0.0 and pareto(sums, x, y) == ["complete"]
    svg = frontier_svg(sums, x, y)
    assert len(ET.fromstring(svg).findall(f"{SVG}circle")) == 1
    assert "Left out, a metric is missing or incomplete: partial" in svg


def map_case():
    uc = UseCase(
        "u",
        [
            task(did("refund", order="A1"), says("refunded"), id="refund"),
            task(never("refund"), says("30 days"), id="late"),
        ],
    )
    eps = [
        Episode("refund", "agent", 0, actions=[REFUND], reply="refunded"),
        Episode("refund", "agent", 1, actions=[REFUND], reply="sorry"),  # says fails
        Episode("late", "agent", 0, actions=[REFUND], reply="30 days"),  # never fails
        Episode("late", "agent", 1, actions=[REFUND], reply="30 days"),
    ]
    return uc, {"agent": uc.grade(eps)}


def test_the_failure_map_gives_each_task_a_row_and_each_kind_of_check_a_column():
    assert check_kind("did refund(order='A1')") == "did refund"
    assert check_kind("before refund(order='A1'): approve") == "before refund"
    _, grades = map_case()
    svg = ET.fromstring(failure_map_svg(grades))
    tips = {t.text for t in svg.iter(f"{SVG}title")}
    assert "agent · refund · says: 1 of 2 runs failed" in tips
    assert "agent · late · never refund: 2 of 2 runs failed" in tips
    assert "agent · refund · did refund: 0 of 2 runs failed" in tips
    labels = {t.text for t in svg.findall(f".//{SVG}text")}
    assert {"refund", "late", "did refund", "says", "never refund"} <= labels
    # "did refund" is not a check of "late", nor "never refund" of "refund": dots, not cells
    assert len(svg.findall(f"{SVG}circle")) == 2


def test_the_failure_map_by_run_has_one_cell_per_task_and_run():
    _, grades = map_case()
    svg = ET.fromstring(failure_map_svg(grades, by="runs"))
    tips = [t.text for t in svg.iter(f"{SVG}title") if "runs failed" in t.text]
    assert len(tips) == 4 and "agent · refund · 2: 1 of 1 runs failed" in tips
    with pytest.raises(ValueError, match="by"):
        failure_map_svg(grades, by="tasks")
    lost = [Grade(g.task, g.episode, [], [], [], dropped=True) for g in grades["agent"]]
    for nothing in ([], lost):
        with pytest.raises(ValueError, match="no graded runs"):
            failure_map_svg({"agent": nothing})


def test_the_failure_map_shows_run_errors_beside_groups_of_your_own():
    uc = UseCase("u", [task(state())])
    grades = {"h": uc.grade([Episode("t", "h", 0, state_ok=True, infra_error=True)])}
    svg = failure_map_svg(grades, group=lambda name: "outcome")
    tips = {t.text for t in ET.fromstring(svg).iter(f"{SVG}title")}
    assert "h · t · no run error: 1 of 1 runs failed" in tips
    assert "h · t · outcome: 0 of 1 runs failed" in tips


def test_the_failure_map_leaves_out_the_runs_that_the_use_case_drops():
    uc = UseCase("u", [task(state())], infra="drop")
    lost = Episode("t", "h", 0, infra_error=True, status="error")
    grades = {"h": uc.grade([lost, Episode("t", "h", 1, state_ok=True)])}
    for by, col in (("checks", "state"), ("runs", "2")):
        svg = failure_map_svg(grades, by=by)
        tips = [t.text for t in ET.fromstring(svg).iter(f"{SVG}title")]
        assert tips[1:] == [f"h · t · {col}: 0 of 1 runs failed"]


def test_figures_are_ascii_so_that_no_encoding_can_break_them():
    uc = UseCase("u", [task(state(), id="Rückgabe")])
    grades = {"агент": uc.grade([Episode("Rückgabe", "агент", 0, state_ok=True, cost_usd=1.0)])}
    frontier = frontier_svg({"агент": summarize(grades["агент"])}, "cost_per_task", "success")
    for svg in (failure_map_svg(grades), frontier):
        assert svg.isascii() and "агент" in {t.text for t in ET.fromstring(svg).iter(f"{SVG}text")}


def test_figures_escape_what_a_harness_or_a_task_is_called():
    odd = "<b>&\x07\ufffe\ud83d"  # XML has no bell, no U+FFFE and no half of an emoji
    uc = UseCase("u", [task(state(), id=odd)])
    grades = {"<i>": uc.grade([Episode(odd, "<i>", 0, actions=[Action("a")])])}
    texts = [t.text for t in ET.fromstring(failure_map_svg(grades)).iter(f"{SVG}text")]
    assert "<b>&" in texts and "<i>" in texts
