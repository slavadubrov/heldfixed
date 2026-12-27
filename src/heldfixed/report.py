"""Markdown for people: summaries, comparisons, rankings, and what a harness failed."""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from heldfixed.core import Episode, Grade
from heldfixed.decisions import Comparison, Rank
from heldfixed.metrics import (
    COSTS,
    by_harness,
    by_tag,
    by_task,
    decimals,
    failures,
    mean_metric,
)

LABELS = {
    "success": "Success",
    "pass^k": "pass^k",
    "violations": "Violations",
    "cost_per_task": "$ per task",
    "cost_per_success": "$ per success",
    "latency_p50": "p50 latency, s",
    "latency_p95": "p95 latency, s",
    "calls_per_task": "Calls per task",
    "tokens_per_task": "Tokens per task",
    "infra_errors": "Infra errors",
    "unknown_verdicts": "Undecided",
}


def markdown_table(head: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    def cell(text: str) -> str:
        return " ".join(text.splitlines()).replace("|", r"\|")

    top, *rest = ("| " + " | ".join(map(cell, row)) + " |" for row in (head, *rows))
    return "\n".join([top, "|---" * len(head) + "|", *rest])


def _with_interval(name: str, s: Mapping[str, Any]) -> str:
    """A value with its interval in brackets: 0.875 (0.746 to 0.964)."""
    value, ci, digits = s.get(name), s.get(f"{name}_ci"), decimals(name)
    if value is None:
        return "unknown"
    if isinstance(value, int) and f"{name}_ci" not in s:  # a count, such as violations
        return f"{value} (dropped)" if name == "infra_errors" and s.get("dropped") else str(value)
    text = f"{value:.{digits}f}"
    if ci:
        text += f" ({ci[0]:.{digits}f} to {ci[1]:.{digits}f})"
    if name in COSTS and s.get("unknown_cost"):
        text += f" ({s['unknown_cost']} unknown)"
    return text + (f", k={s['k']}" if name == "pass^k" else "")


def table(summaries: Mapping[str, Mapping[str, Any]]) -> str:
    """One row per harness. A rate, a cost, a latency or a usage value is followed by its
    95% interval over tasks. Metrics that no harness has are named below the table."""
    known = [*LABELS, *(m for s in summaries.values() for m in s if f"{m}_ci" in s)]
    shown = [
        m for m in dict.fromkeys(known) if any(s.get(m) is not None for s in summaries.values())
    ]
    absent = [m for m in dict.fromkeys(known) if m not in shown]
    text = markdown_table(
        ["Harness", *(LABELS.get(m, m) for m in shown)],
        [[name, *(_with_interval(m, s) for m in shown)] for name, s in summaries.items()],
    )
    return text + (f"\n\nNot measured: {', '.join(absent)}" if absent else "")


def tag_table(grades: Mapping[str, Sequence[Grade]]) -> str:
    """The success of each harness on each kind of task. A task counts under each of its
    tags. Few tasks per tag give wide intervals: use it to find where to look, not to decide."""
    tags = {name: by_tag(gs) for name, gs in grades.items()}
    rows = []
    for tag in dict.fromkeys(tag for groups in tags.values() for tag in groups):
        tasks = {g.task.id for groups in tags.values() for g in groups.get(tag, ())}
        cells = []
        for groups in tags.values():
            usable = [g for g in groups.get(tag, ()) if not g.dropped]
            value, ci = mean_metric(usable, "success", 1)
            cells.append(_with_interval("success", {"success": value, "success_ci": ci}))
        rows.append([tag, str(len(tasks)), *cells])
    return markdown_table(["Tag", "Tasks", *grades], rows)


def comparison(c: Comparison) -> str:
    """A comparison: the decision and its reasons, then the paired difference of every
    metric."""
    rows = []
    for name, delta in c.deltas.items():
        if delta is None:
            rows.append([name, "unknown", ""])
            continue
        value, (lo, hi) = delta
        digits = decimals(name)
        rows.append([name, f"{value:+.{digits}f}", f"{lo:+.{digits}f} to {hi:+.{digits}f}"])
    lines = [
        f"**{c.candidate}** against **{c.base}** on {_tasks(c.tasks)}: **{c.decision}**",
        "",
        *(f"- {reason}" for reason in c.reasons),
        "",
        markdown_table(["Metric", "Candidate minus base", "Interval"], rows),
        "",
    ]
    if c.left_out:
        lines.append(f"Left out, every run of one harness was lost: {', '.join(c.left_out)}.")
    # By position, base then candidate: a caller may have renamed c.base and c.candidate.
    sb, sc = c.summaries.values()
    if sb["infra_errors"] or sc["infra_errors"]:
        lines.append(
            f"Infrastructure errors: {sb['infra_errors']} of {sb['episodes']} runs of {c.base},"
            f" {sc['infra_errors']} of {sc['episodes']} of {c.candidate}. They"
            f" {'are left out' if sb['dropped'] or sc['dropped'] else 'count as failed'}."
        )
    models = [sb["models"], sc["models"]]
    if all(models) and models[0] != models[1]:  # the model was meant to stay fixed
        lines.append(f"The models differ: {', '.join(models[0])} against {', '.join(models[1])}.")
    lines.append(
        f"Better on {_tasks(len(c.better))}, worse on {len(c.worse)}. Intervals are at"
        f" {100 * c.level:g}%."
    )
    return "\n".join(lines)


def ranking(ranks: Sequence[Rank]) -> str:
    """The result of rank(): the places that the evidence allows each harness."""
    metric = ranks[0].metric
    rows = [
        [
            f"{r.best} to {r.worst}" if r.best < r.worst else str(r.best),
            r.harness,
            _with_interval(metric, {metric: r.value, f"{metric}_ci": r.ci}),
            ", ".join(r.beats) or "none",
        ]
        for r in ranks
    ]
    return markdown_table(["Place", "Harness", LABELS.get(metric, metric), "Better than"], rows)


def digest(grades: Sequence[Grade], *, samples: int = 1, limit: int = 1500) -> str:
    """What one harness failed, task by task: the input, the failed checks with how many
    runs failed each, and ``samples`` failing runs with the reply, the recorded actions, the
    error and ``Episode.extra`` (put a trace there). It is what a person or a program reads
    before changing the harness. ``limit`` cuts long fields."""
    if len(names := by_harness(grades)) != 1:
        raise ValueError(f"digest takes one harness, got {sorted(names)}; split with by_harness()")
    if samples < 0:
        raise ValueError(f"samples is {samples}; it cannot be negative")
    grades = [g for g in grades if not g.dropped]
    if not grades:
        return f"# {next(iter(names))}: every run ended in an infrastructure error\n"
    tasks = by_task(grades)
    failing = {t: gs for t, gs in tasks.items() if not all(g.passed for g in gs)}
    success = statistics.fmean(statistics.fmean(g.passed for g in gs) for gs in tasks.values())
    failed = failures(grades)
    out = [
        f"# {grades[0].episode.harness}: {len(tasks) - len(failing)} of {len(tasks)} tasks pass"
        f" every run (success {success:.2f})"
    ]
    for task_id, gs in failing.items():
        task, n = gs[0].task, len(gs)
        out += ["", f"## {task_id}: {sum(g.passed for g in gs)} of {n} runs passed", ""]
        if task.tags:
            out += ["Tags: " + ", ".join(task.tags), ""]
        out += ["Input:", "", _quote(task.input, limit), "", "Failed checks:", ""]
        out += [f"- `{name}` in {count} of {n} runs" for name, count in failed[task_id].items()]
        for g in [g for g in gs if not g.passed][:samples]:
            out += _run_shown(g.episode, limit)
    if passing := [t for t in tasks if t not in failing]:
        out += ["", "## Passing every run", "", ", ".join(passing)]
    return "\n".join(out) + "\n"


def _run_shown(e: Episode, limit: int) -> Iterator[str]:
    yield f"\nRun {e.trial} ended `{e.status}`. Reply:\n"
    yield _quote("(no reply)" if e.reply is None else e.reply, limit) + "\n"
    if e.actions is not None:
        actions = "; ".join(f"{a.name}({json.dumps(a.args, default=str)})" for a in e.actions)
        yield "Recorded actions: " + (_cut(actions, limit) or "none")
    if e.error:
        yield "Error: " + _cut(e.error, limit)
    if e.extra:
        yield "Trace: " + _cut(json.dumps(e.extra, ensure_ascii=False, default=str), limit)


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f" … ({len(text) - limit} more)"


def _quote(text: Any, limit: int) -> str:
    return "\n".join("> " + line for line in _cut(str(text), limit).splitlines() or [""])


def _tasks(n: int) -> str:
    return f"{n} task" + "s" * (n != 1)
