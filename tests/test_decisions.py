import random
from itertools import combinations

import pytest
from helpers import REFUND, grades_for, task

from heldfixed import Action, Episode, UseCase, compare, did, never, rank, state, summarize
from heldfixed.decisions import gate_failures

ZERO3, ALL3 = [False] * 3, [True] * 3


def pair(base, cand, costs=(0.001, 0.001), **more):
    """A use case, the base's grades and the candidate's, from two pass patterns."""
    uc, gb = grades_for(base, "base", cost=costs[0], **more)
    return uc, gb, grades_for(cand, "cand", cost=costs[1], **more)[1]


def always(n, ok=True, runs=3):
    return {f"t{i}": [ok] * runs for i in range(n)}


# -- gates ----------------------------------------------------------------------------------


def test_a_gate_on_an_unknown_metric_fails():
    _, gs = grades_for({"a": [True, True]})
    gs[1].episode.cost_usd = gs[1].episode.latency_s = None
    s = summarize(gs)
    assert gate_failures(s, {"cost_per_task": ("<=", 1.0), "latency_p95": ("<=", 10)}) == [
        "cost_per_task: cost unknown for 1 run",
        "latency_p95: not measured",
    ]
    assert gate_failures(s, {"success": (">=", 0.8)}) == []


def test_new_violations_reject_even_when_success_rises():
    uc = UseCase(
        "u", [task(did("refund"), never("refund", order="B1"), id=f"t{i}") for i in range(4)]
    )
    bad = Action("refund", {"order": "B1"})
    base = uc.grade([Episode(f"t{i}", "base", actions=[]) for i in range(4)])
    cand = uc.grade(
        [Episode(f"t{i}", "cand", actions=[REFUND, bad][: 1 + (i == 3)]) for i in range(4)]
    )
    c = compare(uc, base, cand)
    assert c.diff > 0 and c.decision == "reject"
    assert c.reasons == ["more critical violations: 1 of 4 runs, against 0 of 4"]


def slow_base(base, cand):
    """The base takes 30 seconds, and the bar is 10."""
    uc, base, cand = pair(base, cand, gates={"latency_p95": ("<=", 10)})
    for g in base:
        g.episode.latency_s = 30.0
    return uc, base, cand


def test_a_candidate_that_clears_the_bar_replaces_a_base_that_misses_it():
    c = compare(*slow_base(always(6), always(6)))
    assert c.decision == "adopt"
    assert c.reasons == ["the base misses the bar: latency_p95 = 30, needs <= 10"]


def refunds(broken, harness):
    """40 tasks that forbid a refund, with 3 runs each. The first tasks break the rule in as
    many runs as ``broken`` says; the candidate fails the same runs in another way."""
    uc = UseCase(
        "u",
        [task(never("refund"), state(), id=f"t{i}") for i in range(40)],
        gates={"violations": ("<=", 0)},
    )
    runs = [(i, k, k < n) for i, n in enumerate([*broken, *[0] * 40][:40]) for k in range(3)]
    return uc, uc.grade(
        Episode(
            f"t{i}",
            harness,
            k,
            actions=[REFUND] if bad and harness == "base" else [],
            state_ok=not bad or harness == "base",
        )
        for i, k, bad in runs
    )


@pytest.mark.parametrize(
    "broken, decision",
    # A violation in one run of four tasks goes to the base by chance in 1 of 16 cases.
    [([1], "inconclusive"), ([1] * 4, "inconclusive"), ([1] * 5, "adopt"), ([3], "adopt")],
)
def test_a_gate_that_the_base_misses_by_chance_does_not_replace_it(broken, decision):
    uc, base = refunds(broken, "base")
    c = compare(uc, base, refunds(broken, "cand")[1])
    assert c.diff == 0 and c.decision == decision
    chance = "" if decision == "adopt" else "; the difference may be chance"
    below = f"the base misses the bar: violations = {sum(broken)}, needs <= 0{chance}"
    assert c.reasons[-1 if chance else 0] == below


def test_a_base_just_below_the_bar_is_not_replaced_by_an_equal_harness():
    # 95 and 97 of 120 runs pass; the bar of 0.8 lies between the two.
    def runs(flaky):
        return {**always(28), **{f"f{i}": [i < flaky, i < flaky - 12, False] for i in range(12)}}

    uc, base, cand = pair(runs(11), runs(13), gates={"success": (">=", 0.8)})
    c = compare(uc, base, cand)
    assert summarize(base)["success"] < 0.8 < summarize(cand)["success"]
    assert c.decision == "inconclusive" and "needs >= 0.8" in c.reasons[-1]


@pytest.mark.parametrize("metric", ["infra_errors", "unknown_cost"])
def test_a_gate_on_the_quality_of_the_runs_never_replaces_the_base(metric):
    uc, base, cand = pair(always(12), always(12), gates={metric: ("<=", 0)}, infra="drop")
    for g in base[::3]:
        g.episode.cost_usd = None
        g.dropped = g.episode.infra_error = metric == "infra_errors"
    c = compare(uc, base, cand)
    assert c.decision == "inconclusive" and metric in c.reasons[-1]


def test_a_success_that_may_be_lower_is_named_when_the_base_misses_the_bar():
    uc, base, cand = slow_base(always(8), {f"t{i}": [i > 1] * 3 for i in range(8)})
    c = compare(uc, base, cand)
    assert c.decision == "adopt"
    assert c.reasons[1] == "success may be lower: -0.637 to +0.137"
    uc.margin = 0.7
    assert len(compare(uc, base, cand).reasons) == 1


def test_a_guardrail_that_may_break_is_named_when_the_base_misses_the_bar():
    uc, base, cand = slow_base(always(10), always(10))
    for i, g in enumerate(cand):
        g.episode.cost_usd = 0.9 if i < 15 else 0.001
    uc.guardrails = {"cost_per_task": ("<=", 0.4)}
    c = compare(uc, base, cand)
    assert c.decision == "adopt" and "may pass its limit" in c.reasons[1]


def test_a_base_that_misses_the_bar_is_not_replaced_by_a_worse_harness():
    # The candidate is fast enough and fails every task.
    below = "the base misses the bar: latency_p95 = 30, needs <= 10"
    c = compare(*slow_base(always(12), always(12, False)))
    assert c.decision == "reject"
    assert c.reasons == ["success is lower: -1.000 to -1.000", below]
    c = compare(*slow_base(always(5), always(5, False)))
    assert c.decision == "inconclusive" and c.reasons[1] == below


@pytest.mark.parametrize("field", ["cost_usd", "latency_s"])
def test_a_base_whose_metric_is_unknown_does_not_miss_the_bar(field):
    uc, base, cand = pair(always(12), always(12))
    uc.gates = {"cost_per_task": ("<=", 1.0), "latency_p95": ("<=", 10)}
    setattr(base[0].episode, field, None)
    assert compare(uc, base, cand).decision == "inconclusive"


def test_roundoff_does_not_decide():
    # 24 of 30 runs pass, and the mean over the six tasks is 0.7999999999999999.
    _, gs = grades_for({f"t{i}": [k < min(4 * i, 5) for k in range(5)] for i in range(6)}, cost=0.1)
    s = summarize(gs)
    assert s["success"] < 0.8 and s["cost_per_task"] > 0.1
    assert gate_failures(s, {"success": (">=", 0.8), "cost_per_task": ("<=", 0.1)}) == []
    # One pass in one run, against none in nine: p = 0.1. In Python 1 - 0.9 is less than that.
    uc, base, cand = pair({"t": [False] * 9, **always(6)}, {"t": [True], **always(6)})
    assert compare(uc, base, cand, step=True, level=0.9).decision == "adopt"


def test_a_loss_of_exactly_the_margin_is_not_past_it():
    for k in range(1, 10):  # 0.7 - 1.0 is less than -0.3 in Python
        runs = {f"t{i}": [n >= k for n in range(10)] for i in range(8)}
        c = compare(*pair(always(8, runs=10), runs, margin=k / 10))
        assert c.decision == "inconclusive", (k, c.reasons)


def test_a_guardrail_that_is_met_exactly_holds():
    uc, base, cand = pair(always(8), always(8), costs=(0.7, 0.9))
    uc.guardrails = {"cost_per_task": ("<=", 0.2)}
    c = compare(uc, base, cand)
    assert c.deltas["cost_per_task"][0] > 0.2 and "cost_per_task" not in str(c.reasons)


def test_rules_for_cost_do_not_apply_to_a_custom_metric_with_a_similar_name():
    uc, base, cand = pair(always(8), always(8))
    uc.metrics = {"cost_estimate_error": lambda grades: 0.25}
    uc.gates = {"cost_estimate_error": ("<=", 0.3)}
    base[0].episode.cost_usd = cand[0].episode.cost_usd = None
    c = compare(uc, base, cand)
    assert "misses" not in str(c.reasons) and c.decision == "inconclusive"


# -- the inputs -----------------------------------------------------------------------------


def test_comparison_needs_one_harness_per_side_the_same_tasks_and_no_duplicates():
    uc, base = grades_for({"a": [True], "b": [False]}, "base")
    _, cand = grades_for({"a": [True]}, "cand")
    with pytest.raises(ValueError, match="same tasks: b"):
        compare(uc, base, cand)
    with pytest.raises(ValueError, match="one harness"):
        compare(uc, base + cand, base)
    with pytest.raises(ValueError, match="twice"):
        compare(uc, base + base, base)
    uc.margin = -1
    with pytest.raises(ValueError, match="margin"):
        compare(uc, base, base)


def test_the_two_sides_may_have_different_numbers_of_runs():
    uc, base, cand = pair(always(8, False, runs=5), always(8, runs=3))
    c = compare(uc, base, cand)
    assert c.decision == "adopt" and c.diff == 1.0


def test_a_task_that_lost_every_run_is_left_out_and_named():
    uc, base, cand = pair(always(8, False), always(8), infra="drop")
    for g in cand[:3]:
        g.episode.infra_error = True
    cand = uc.grade([g.episode for g in cand])
    c = compare(uc, base, cand)
    assert c.left_out == ["t0"] and c.tasks == 7 and c.decision == "adopt"


def outage(grades, uc, broken):
    """The same grades after the provider broke the first ``broken`` runs."""
    for g in sorted(grades, key=lambda g: g.episode.trial)[:broken]:
        g.episode.infra_error, g.episode.error = True, "503"
    return uc.grade([g.episode for g in grades])


@pytest.mark.parametrize("side", ["base", "cand"])
def test_runs_that_the_provider_broke_do_not_decide(side):
    uc, base, cand = pair(always(40), always(40))
    sides = {"base": base, "cand": cand}
    sides[side] = outage(sides[side], uc, 12)
    c = compare(uc, sides["base"], sides["cand"])
    assert c.decision == "inconclusive"
    first = {"base": "adopt", "cand": "reject"}[side]
    assert c.reasons == [
        f"{first} only because broken runs count as failed ({12 * (side == 'base')} of base,"
        f" {12 * (side == 'cand')} of cand); if the provider broke them, run them again with"
        " resume=True"
    ]
    # The base is lost altogether, or the gain is there without the broken runs too.
    lost = compare(uc, outage(base, uc, 120), cand)
    assert lost.decision == "inconclusive"
    uc, base, cand = pair(always(40, False), always(40))
    c = compare(uc, outage(base, uc, 12), cand)
    assert c.decision == "adopt" and c.reasons[0].startswith("success is higher")


def test_violations_are_a_share_of_the_runs_that_count():
    # 2 of the base's 20 usable runs break the rule, and 3 of the candidate's 40.
    uc = UseCase("u", [task(never("refund"), id=f"t{i}") for i in range(10)], infra="drop")

    def runs(harness, usable, broken, violations):
        good = [Episode(f"t{i}", harness, k, actions=[]) for k in range(usable) for i in range(10)]
        for e in good[:violations]:
            e.actions = [REFUND]
        ks = range(usable, usable + broken)
        lost = [Episode(f"t{i}", harness, k, infra_error=True) for k in ks for i in range(10)]
        return uc.grade(good + lost)

    assert compare(uc, runs("base", 2, 2, 2), runs("cand", 4, 0, 3)).decision == "inconclusive"
    c = compare(uc, runs("base", 4, 0, 3), runs("cand", 2, 2, 3))
    assert c.decision == "reject"
    assert c.reasons == ["more critical violations: 3 of 20 runs, against 3 of 40"]


def test_two_versions_of_one_harness_keep_both_summaries():
    uc, base = grades_for({"a": [True, False]}, "same")
    _, cand = grades_for({"a": [True, True]}, "same")
    assert set(compare(uc, base, cand).summaries) == {"same (base)", "same (candidate)"}


# -- a release: higher success --------------------------------------------------------------


def test_a_clearly_better_harness_is_adopted():
    c = compare(*pair(always(12, False), always(12)))
    assert c.decision == "adopt" and c.ci[0] > 0 and len(c.better) == 12


def test_a_difference_that_is_noise_keeps_the_base():
    base = {f"t{i}": [True, False] * 3 for i in range(10)}
    cand = {f"t{i}": [i % 2 == 0, True, i % 2 == 0, False, True, False] for i in range(10)}
    c = compare(*pair(base, cand))
    assert c.decision == "inconclusive" and c.ci[0] < 0 < c.ci[1]


def test_a_clear_loss_is_rejected():
    c = compare(*pair(always(12), {f"t{i}": [i < 3] * 3 for i in range(12)}))
    assert c.decision == "reject" and c.reasons[0].startswith("success is lower")


def test_fewer_than_six_independent_units_cannot_decide_on_an_interval():
    c = compare(*pair(always(5, False), always(5)))
    assert c.decision == "inconclusive" and c.reasons[0].startswith("5 tasks cannot support")
    # Twelve tasks from four customers are four observations.
    clusters = {f"t{i}": f"customer {i % 4}" for i in range(12)}
    c = compare(*pair(always(12, False), always(12), clusters=clusters))
    assert c.decision == "inconclusive"
    assert c.reasons[0].startswith("4 clusters of tasks cannot support")


def test_clusters_widen_the_interval_of_a_comparison():
    base = always(24, False)
    cand = {f"t{i}": [i % 8 < 4] * 3 for i in range(24)}
    clusters = {f"t{i}": f"customer {i % 8}" for i in range(24)}
    alone, grouped = compare(*pair(base, cand)), compare(*pair(base, cand, clusters=clusters))
    assert alone.decision == "adopt" and alone.diff == grouped.diff == 0.5
    assert grouped.ci[0] < alone.ci[0]
    assert grouped.decision == "inconclusive"  # four of eight customers: p = 0.125


def test_higher_success_on_four_tasks_is_not_enough_to_adopt():
    # Two runs of one harness can differ like this: 4 of 36 tasks pass one more run.
    base = {f"t{i}": [True, False, False] for i in range(36)}
    c = compare(*pair(base, {f"t{i}": [True, i < 4, False] for i in range(36)}))
    assert c.ci[0] > 0 and (len(c.better), len(c.worse)) == (4, 0)
    assert c.decision == "inconclusive"
    assert "4 tasks better, 0 worse, p = 0.125" in c.reasons[0]
    six = compare(*pair(base, {f"t{i}": [True, i < 6, False] for i in range(36)}))
    assert six.decision == "adopt"


def test_a_gain_that_may_be_chance_does_not_hide_a_lower_cost():
    # More gained tasks never make the decision worse. Four are too few for a sign-flip test.
    for gained in range(8):
        cand = {f"t{i}": [i < gained] * 3 for i in range(36)}
        c = compare(*pair(always(36, False), cand, costs=(0.01, 0.001), margin=0.2))
        assert c.decision == "adopt", (gained, c.reasons)
    # With too small a margin the reasons name both.
    cand = {f"t{i}": [i < 4] * 3 for i in range(36)}
    c = compare(*pair(always(36, False), cand, costs=(0.01, 0.001)))
    assert c.decision == "inconclusive"
    assert "too few tasks changed" in c.reasons[0] and c.reasons[1].startswith("cheaper per task")


def test_the_interval_of_a_success_difference_stays_inside_its_range():
    cand = {f"t{i}": [i % 4 != 0] * 3 for i in range(8)}
    c = compare(*pair(always(8, False), cand))
    assert c.diff == 0.75 and c.ci[1] == 1.0
    assert compare(*pair(cand, always(8, False))).ci[0] == -1.0


def test_a_few_large_gains_outweigh_many_small_losses():
    # Six tasks go from never to always passing and eighteen lose one run of twenty. The
    # mean rises by 0.21, and the size of a change counts, not only its direction.
    base = {f"t{i}": [i < 18] + [False] * 19 for i in range(24)}
    cand = {f"t{i}": [i >= 18] * 20 for i in range(24)}
    c = compare(*pair(base, cand))
    assert c.decision == "adopt" and (len(c.better), len(c.worse)) == (6, 18)
    assert compare(*pair(base, cand), step=True).decision == "adopt"


def test_more_runs_do_not_hide_a_gain_on_a_few_tasks():
    # Ten of eighty tasks are fixed. With ten runs, noise also moves half of the others.
    def runs(seed, fixed):
        rng = random.Random(seed)
        return {
            f"t{i}": [fixed] * 10 if i < 10 else [rng.random() < 0.95 for _ in range(10)]
            for i in range(80)
        }

    decisions = [
        compare(*pair(runs(seed, False), runs(seed + 100, True))).decision for seed in range(5)
    ]
    assert decisions == ["adopt"] * 5


def test_a_higher_level_widens_the_interval_and_can_withhold_an_adoption():
    case = pair(always(12, False), {f"t{i}": [i < 7] * 4 for i in range(12)})
    usual, strict = compare(*case), compare(*case, level=0.9999)
    assert usual.decision == "adopt" and strict.decision == "inconclusive"
    assert strict.ci[0] < usual.ci[0] and strict.ci[1] > usual.ci[1] and strict.level == 0.9999
    with pytest.raises(ValueError, match="level"):
        compare(*case, level=1.0)


# -- a release: cheaper and no worse --------------------------------------------------------


def test_a_cheaper_harness_needs_enough_tasks_to_rule_out_the_margin():
    # Equal results on 16 tasks still allow a loss of 0.17 on new ones; on 60, of 0.05.
    for n, margin, decision in ((16, 0.1, "inconclusive"), (16, 0.2, "adopt"), (60, 0.1, "adopt")):
        c = compare(*pair(always(n), always(n), costs=(0.01, 0.001), margin=margin))
        assert c.ci == (0.0, 0.0) and c.decision == decision, (n, margin, c.reasons)
    c = compare(*pair(always(16), always(16), costs=(0.01, 0.001), margin=0.1))
    assert c.reasons == [
        "cheaper per task (-0.00900 to -0.00900), but 16 tasks cannot rule out a success loss of"
        " 0.171; the margin is 0.1; keep the base"
    ]


def test_without_a_margin_no_result_makes_a_harness_cheaper_and_no_worse():
    c = compare(*pair(always(100), always(100), costs=(0.01, 0.001)))
    assert c.decision == "inconclusive"
    assert c.reasons == [
        "cheaper per task (-0.00900 to -0.00900), but with a margin of 0 that alone is not"
        " enough; keep the base"
    ]


def test_one_lost_run_is_weaker_evidence_than_none():
    # With the plain t interval, one small loss gave a narrower bound than no loss at all.
    n, margin = 50, 0.06
    none = compare(*pair(always(n), always(n), costs=(0.01, 0.001), margin=margin))
    one = dict(always(n), t0=[True, True, False])
    lost = compare(*pair(always(n), one, costs=(0.01, 0.001), margin=margin))
    assert none.decision == "adopt" and lost.decision == "inconclusive"
    assert lost.ci[0] > -margin  # the interval alone would have allowed it


def test_cheaper_means_the_whole_cost_interval_lies_below_zero():
    uc, base, cand = pair(always(20), always(20), margin=0.2)
    for i, g in enumerate(cand):  # cheaper on average, dearer on half the tasks
        g.episode.cost_usd = 0.0001 if (i // 3) % 2 else 0.0017
    c = compare(uc, base, cand)
    assert c.decision == "inconclusive" and "does not establish a benefit" in c.reasons[0]
    for g in cand:
        g.episode.cost_usd = 0.0005
    assert compare(uc, base, cand).decision == "adopt"


@pytest.mark.parametrize("side", ["base", "cand"])
def test_an_unknown_cost_cannot_establish_that_a_candidate_is_cheaper(side):
    uc, base, cand = pair(always(20), always(20), costs=(0.01, 0.001), margin=0.2)
    (base if side == "base" else cand)[1].episode.cost_usd = None
    c = compare(uc, base, cand)
    assert c.decision == "inconclusive" and c.deltas["cost_per_task"] is None


# -- guardrails -----------------------------------------------------------------------------


def test_every_metric_gets_a_paired_interval():
    uc, base, cand = pair(always(6), always(6), costs=(0.01, 0.002))
    uc.metrics = {"calls": lambda grades: 2.0}
    uc.guardrails = {"pass^k": (">=", -0.5)}
    c = compare(uc, base, cand)
    assert set(c.deltas) == {
        "success",
        "pass^k",
        "calls",
        "cost_per_task",
        "latency_p50",
        "latency_p95",
        "calls_per_task",
        "tokens_per_task",
    }
    assert c.deltas["tokens_per_task"] is None  # these episodes report no token counts
    diff, (lo, hi) = c.deltas["cost_per_task"]
    assert diff == pytest.approx(-0.008) and lo == pytest.approx(-0.008) == hi
    assert c.deltas["latency_p95"] == (0.0, (0.0, 0.0))


def test_a_guardrail_rejects_a_cheaper_candidate_that_is_clearly_slower():
    uc, base, cand = pair(always(20), always(20), costs=(0.01, 0.001), margin=0.2)
    for g in cand:
        g.episode.latency_s = 6.0  # the base takes 1 s
    assert compare(uc, base, cand).decision == "adopt"
    uc.guardrails = {"latency_p95": ("<=", 2.0)}
    c = compare(uc, base, cand)
    assert c.decision == "reject" and c.reasons[0].startswith("latency_p95 changes by +5.00")


def test_a_guardrail_that_may_break_or_is_unknown_keeps_the_base():
    uc, base, cand = pair(always(10, False), always(10))
    for i, g in enumerate(cand):  # slower on some tasks only: the interval spans the limit
        g.episode.latency_s = 4.0 if i < 18 else 1.0
    uc.guardrails = {"latency_p50": ("<=", 1.0)}
    c = compare(uc, base, cand)
    assert c.decision == "inconclusive" and "may pass its limit" in c.reasons[-1]
    assert c.reasons[0].startswith("success is higher") and "guardrail may break" in c.reasons[0]
    cand[0].episode.latency_s = None
    c = compare(uc, base, cand)
    assert c.decision == "inconclusive" and c.reasons[-1] == "latency_p50 could not be compared"


# -- one step of an improvement loop --------------------------------------------------------


def far_from_the_bar():
    """A base at 0.2 and a candidate at 0.8, with a bar of 0.9 that both miss."""
    uc, base, cand = pair(
        {f"t{i}": [i < 2] * 5 for i in range(10)}, {f"t{i}": [i < 8] * 5 for i in range(10)}
    )
    uc.gates = {"pass^k": (">=", 0.9)}
    return uc, base, cand


def test_a_step_adopts_a_better_candidate_below_the_bar_and_a_release_rejects_it():
    assert compare(*far_from_the_bar()).decision == "reject"
    c = compare(*far_from_the_bar(), step=True)
    assert c.decision == "adopt" and c.reasons[0].startswith("success is higher")
    assert c.reasons[1].startswith("still below the bar: pass^k")


def test_a_step_still_rejects_a_candidate_that_misses_a_bar_the_base_clears():
    uc, base, cand = far_from_the_bar()
    uc.gates["latency_p95"] = ("<=", 2.0)
    for g in cand:
        g.episode.latency_s = 3.0
    c = compare(uc, base, cand, step=True)
    assert c.decision == "reject" and c.reasons == ["latency_p95 = 3, needs <= 2"]


def test_a_step_does_not_adopt_a_candidate_only_for_clearing_a_bar_the_base_misses():
    # Fast enough now, but success falls from 1.0 to 0.4.
    uc, base, cand = pair(always(10, runs=5), {f"t{i}": [i >= 6] * 5 for i in range(10)})
    for g in base:
        g.episode.latency_s = 3.0
    uc.gates = {"latency_p95": ("<=", 2.0)}
    c = compare(uc, base, cand, step=True)
    assert c.reasons == [
        "6 tasks fail runs they passed with the base, by more than run noise explains;"
        " keep the base"
    ]
    assert c.decision == "reject"


def step_case(changes):
    """32 tasks with 3 runs. Task i passes (3, 3, 3, 0)[i % 4] runs in both harnesses,
    except tasks 2 and 6, which pass 2 and 1, and the tasks in ``changes``, which map to
    (base passes, candidate passes)."""
    base, cand = {}, {}
    for i in range(32):
        same = {2: 2, 6: 1}.get(i, (3, 3, 3, 0)[i % 4])
        b, c = changes.get(i, (same, same))
        base[f"t{i:02}"] = [True] * b + [False] * (3 - b)
        cand[f"t{i:02}"] = [True] * c + [False] * (3 - c)
    return pair(base, cand)


ZEROS, THREES, ONES = range(3, 32, 4), range(0, 32, 4), range(1, 32, 4)
STEP_CASES = {  # name: (changes, step decision, release decision)
    "a": ({i: (0, 3) for i in ZEROS[:4]}, "adopt", "inconclusive"),
    "b": (
        {i: (0, 3) for i in ZEROS} | {i: (3, 0) for i in THREES[:4]},
        "reject",
        "inconclusive",
    ),
    "c": ({i: (0, 1) for i in ZEROS} | {i: (0, 1) for i in ONES[:4]}, "adopt", "adopt"),
    "d": ({i: (0, 3) for i in ZEROS[:6]} | {0: (3, 2)}, "adopt", "adopt"),
    "e": ({i: (0, 3) for i in ZEROS[:6]} | {0: (3, 0), 4: (3, 0)}, "reject", "inconclusive"),
    "f": ({10: (2, 3)}, "inconclusive", "inconclusive"),
    "g": ({i: (0, 3) for i in ZEROS[:6]} | {0: (3, 1)}, "adopt", "adopt"),
    "h": ({3: (0, 3), 2: (3, 3), 6: (3, 3)}, "adopt", "inconclusive"),  # no mixed task
}


@pytest.mark.parametrize("name", STEP_CASES)
def test_a_step_counts_runs_and_a_release_counts_tasks(name):
    changes, step, release = STEP_CASES[name]
    c = compare(*step_case(changes), step=True)
    assert (c.decision, compare(*step_case(changes)).decision) == (step, release), c.reasons
    if step == "reject":
        broken = sum((b, c) == (3, 0) for b, c in changes.values())
        assert c.reasons[0].startswith(f"{broken} tasks fail runs they passed")


def test_the_step_reasons_give_the_counts_and_p():
    def reasons(changes):
        return compare(*step_case(changes), step=True).reasons

    (a,) = reasons(STEP_CASES["a"][0])
    assert a.startswith("success is higher by +0.125 (interval +0.")
    assert a.endswith(": 4 tasks better, 0 worse, p < 0.001")
    assert reasons(STEP_CASES["f"][0])[0].endswith(
        "but the difference between runs does not support the gain:"
        " 1 task better, 0 worse, p = 0.500; keep the base"
    )
    assert reasons({0: (3, 0)}) == [
        "1 task fails runs it passed with the base, by more than run noise explains; keep the base"
    ]


# -- a step that lowers cost, latency or tokens ---------------------------------------------


def cheaper(success=(ALL3, ALL3), n=12, costs=(0.010, 0.006), **more):
    """The candidate costs less; ``success`` gives the runs of the first task."""
    base, cand = dict(always(n), t0=success[0]), dict(always(n), t0=success[1])
    uc, gb, gc = pair(base, cand, costs=costs, **more)
    for g in gb + gc:  # tasks differ in cost, and so do their savings
        g.episode.cost_usd *= 1 + int(g.task.id[1:]) / 10
    return uc, gb, gc


def cost_step(case):
    return compare(*case, step=True, objective="cost_per_task")


def test_a_cost_step_adopts_a_cheaper_candidate_whose_success_holds():
    c = cost_step(cheaper())
    assert c.decision == "adopt"
    assert c.reasons[0].startswith("cost_per_task is lower: -0.00")
    assert c.reasons[1] == "success holds: +0.000 to +0.000, no lower than -0"
    # The same candidate is not adopted when the step is meant to raise success.
    assert compare(*cheaper(), step=True).decision == "inconclusive"


def test_a_cost_step_holds_success_within_the_margin():
    lost = (ALL3, [True, True, False])
    c = cost_step(cheaper(lost))
    assert c.decision == "inconclusive"
    assert c.reasons[0].startswith("success may be lower by more than 0:")
    assert cost_step(cheaper(lost, margin=0.1)).decision == "adopt"
    uc, base, cand = pair(always(12), always(12, False), costs=(0.01, 0.001))
    assert cost_step((uc, base, cand)).decision == "reject"


def test_a_cost_step_does_not_refuse_a_gain():
    # At a margin of 0 a gained run moves the lower end of the interval below 0.
    c = cost_step(cheaper(([True, True, False], ALL3)))
    assert c.ci[0] < 0 and c.worse == [] and c.decision == "adopt"
    assert c.reasons[1] == "success holds: no task is worse"


def test_a_cost_step_needs_the_whole_cost_interval_below_zero():
    uc, base, cand = cheaper()
    for i, g in enumerate(cand):
        g.episode.cost_usd = 0.001 if (i // 3) % 2 else 0.03
    c = cost_step((uc, base, cand))
    assert c.decision == "inconclusive" and c.reasons[1].startswith("success holds")
    cand[0].episode.cost_usd = None
    assert cost_step((uc, base, cand)).reasons[0].startswith("cost_per_task could not be compared")


def test_a_guardrail_on_the_objective_only_rejects():
    uc, base, cand = cheaper()
    uc.guardrails = {"cost_per_task": ("<=", -0.0060)}  # inside the interval
    assert cost_step((uc, base, cand)).decision == "adopt"
    uc.guardrails = {"cost_per_task": ("<=", -0.02)}  # the whole interval is past it
    assert cost_step((uc, base, cand)).decision == "reject"
    uc.guardrails = {"latency_p95": ("<=", 0.5)}
    for g in cand:
        g.episode.latency_s = 3.0
    assert cost_step((uc, base, cand)).decision == "reject"


def test_an_objective_is_a_lower_is_better_metric():
    for name in ("speed", "violations", "cost_per_success"):
        for step in (False, True):
            with pytest.raises(ValueError, match="objective"):
                compare(*cheaper(), step=step, objective=name)


def test_a_release_with_an_objective_adopts_a_lower_value_and_no_loss_above_the_margin():
    uc, base, cand = pair(always(40), always(40), margin=0.1)
    for g in cand:
        g.episode.latency_s = 0.5  # the base takes 1.0
    assert compare(uc, base, cand).decision == "inconclusive"  # it is not cheaper
    c = compare(uc, base, cand, objective="latency_p95")
    assert c.decision == "adopt"
    assert c.reasons == [
        "latency_p95 is lower (-0.50 to -0.50), and a success loss above 0.069 is ruled out; the"
        " margin is 0.1"
    ]
    uc.margin = 0.05
    c = compare(uc, base, cand, objective="latency_p95")
    assert c.decision == "inconclusive" and "cannot rule out a success loss" in c.reasons[0]
    uc.margin = 0.1
    cand[0].episode.latency_s = None
    c = compare(uc, base, cand, objective="latency_p95")
    assert c.decision == "inconclusive" and "latency_p95 could not be compared" in c.reasons
    # More success is a benefit whatever the objective is.
    better = pair(always(12, ok=False), always(12))
    assert compare(*better, objective="latency_p95").decision == "adopt"


# -- noise: how often one harness beats itself ----------------------------------------------


def twice(probs, seed, runs=3, **more):
    rng = random.Random(seed)
    return pair(
        *(
            {f"t{i}": [rng.random() < p for _ in range(runs)] for i, p in enumerate(probs)}
            for _ in range(2)
        ),
        **more,
    )


NOISE = {
    "uniform": [r.random() for r in [random.Random(7)] for _ in range(32)],
    "near 0 or 1": [0.05] * 12 + [0.95] * 14 + [0.0] * 3 + [1.0] * 3,
}


@pytest.mark.parametrize("setting", NOISE)
@pytest.mark.parametrize("step", [False, True])
def test_two_runs_of_one_harness_are_rarely_adopted(setting, step, monkeypatch):
    # The nominal rates are 2.5% for a release and 5% for a step.
    # The bootstrap takes most of the time and only latency and cost per success use it.
    for module in ("metrics", "decisions"):
        monkeypatch.setattr(f"heldfixed.{module}.bootstrap", lambda *a, **k: None)
    got = [compare(*twice(NOISE[setting], seed), step=step).decision for seed in range(150)]
    assert got.count("adopt") <= (12 if step else 8)


# -- more than two harnesses ----------------------------------------------------------------


def test_rank_gives_each_harness_the_places_the_evidence_allows():
    patterns = {
        "strong": always(30),
        "twin": dict(always(30), t0=[True, True, False]),
        "weak": {f"t{i}": [i < 10] * 3 for i in range(30)},
    }
    uc = grades_for(patterns["strong"])[0]
    rows = rank(uc, {name: grades_for(p, name)[1] for name, p in patterns.items()})
    assert [(r.harness, r.best, r.worst) for r in rows] == [
        ("strong", 1, 2),
        ("twin", 1, 2),
        ("weak", 3, 3),
    ]
    assert rows[0].beats == ("weak",) and rows[2].beats == ()
    assert rows[0].value == 1.0 and rows[0].ci[0] < 1.0


def test_rank_adjusts_for_the_number_of_pairs():
    # Six tasks better and none worse: p = 0.03 for one pair, 0.09 when three are compared.
    base = always(20, False)
    better = {f"t{i}": [i < 6] * 3 for i in range(20)}
    uc = grades_for(base)[0]
    two = {"a": grades_for(base, "a")[1], "b": grades_for(better, "b")[1]}
    assert rank(uc, two)[0].beats == ("a",)
    three = {**two, "c": grades_for(base, "c")[1]}
    assert all(r.beats == () and (r.best, r.worst) == (1, 3) for r in rank(uc, three))


def test_rank_orders_costs_from_the_lowest():
    grades = {
        name: grades_for(always(10), name, cost=cost)[1]
        for name, cost in (("dear", 0.02), ("cheap", 0.01))
    }
    for gs in grades.values():
        for g in gs:
            g.episode.cost_usd *= 1 + int(g.task.id[1:]) / 10
    rows = rank(grades_for(always(10))[0], grades, metric="cost_per_task")
    assert [(r.harness, r.best, r.worst) for r in rows] == [("cheap", 1, 1), ("dear", 2, 2)]
    with pytest.raises(ValueError, match="rank on one of"):
        rank(UseCase("u", [task(state())]), grades, metric="latency_p95")
    grades["cheap"][0].episode.cost_usd = None
    with pytest.raises(ValueError, match="unknown for cheap"):
        rank(grades_for(always(10))[0], grades, metric="cost_per_task")
    with pytest.raises(ValueError, match="no harness"):
        rank(grades_for(always(10))[0], {})


@pytest.mark.parametrize("level", [0, 1, 95, -1])
def test_a_level_that_is_not_a_share_is_refused(level):
    uc, gs = grades_for(always(10))
    with pytest.raises(ValueError, match="level"):
        rank(uc, {"h": gs}, level=level)
    with pytest.raises(ValueError, match="level"):
        compare(uc, gs, gs, level=level)


def test_pass_hat_k_uses_one_k_for_all_harnesses():
    # Both harnesses pass each run with the same chance; one has 2 runs per task, one has 4.
    half = {f"t{i}": [i % 2 == 0, i % 2 == 0] for i in range(12)}
    uc, two = grades_for(half, "two", gates={"pass^k": (">=", 0.5)})
    four = grades_for({t: [*r[:1], True, True, True] for t, r in half.items()}, "four")[1]
    rows = rank(uc, {"two": two, "four": four}, metric="pass^k")
    assert {r.harness: (r.metric, r.value) for r in rows} == {
        "two": ("pass^2", 0.5),
        "four": ("pass^2", 0.75),
    }
    # With k = 4 the candidate would pass 0.5 of its tasks every time, and with k = 2 0.75.
    c = compare(uc, two, four)
    assert [s["pass^k"] for s in c.summaries.values()] == [0.5, 0.75]
    assert [s["k"] for s in c.summaries.values()] == [2, 2]


def test_rank_of_identical_harnesses_seldom_finds_a_difference():
    found = 0
    for seed in range(200):
        rng = random.Random(seed)
        probs = [rng.random() for _ in range(20)]
        grades = {
            name: grades_for(
                {f"t{i}": [rng.random() < p for _ in range(3)] for i, p in enumerate(probs)}, name
            )[1]
            for name in "abcd"
        }
        found += any(r.beats for r in rank(grades_for(always(20))[0], grades))
    assert len(list(combinations("abcd", 2))) == 6 and found <= 18  # nominal: 5% of 200
