"""Read runs that another tool made: Harbor jobs and Inspect logs.

Both functions return a use case, its episodes and what was held fixed, which is what
save_run() takes: ``save_run(*from_harbor("jobs/today"), out="runs/today")``. The use case
has one check per task, the score of the tool. To check more, such as actions that must
never happen, grade the episodes with a UseCase of your own.
"""

from __future__ import annotations

import json
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from heldfixed.core import Action, Episode, Task, state
from heldfixed.usecase import UseCase

Imported = tuple[UseCase, list[Episode], dict[str, Any]]
Row = tuple[tuple[str, int], str, Task, Episode]  # when it started, the model, ...
INSPECT_VALUES = {"C": 1.0, "P": 0.5, "I": 0.0, "N": 0.0}


def from_harbor(
    path: Path | str,
    *,
    harness: str | None = None,
    model: str | None = None,
    score: str | None = None,
    passing: float = 1.0,
) -> Imported:
    """The trials of a Harbor job, or of a folder of jobs.

    A run passes when its reward is at least ``passing``. ``score`` names the reward when
    the verifier wrote several. A trial without a valid reward is an infrastructure error;
    an agent that ran out of time and was still verified is not. ``harness`` renames the
    agent, which you need to compare two versions or two settings of one agent. ``model``
    selects one when the folder has several."""
    rows: list[Row] = []
    versions: dict[str, set[str]] = defaultdict(set)
    for file in sorted(Path(path).rglob("result.json")):
        r = json.loads(file.read_text(encoding="utf-8"))
        if "task_name" not in r:  # the summary of a job
            continue
        agent, steps = r["agent_info"], r.get("step_results") or []
        parts = [r] if r.get("agent_result") else steps
        used = [p.get("agent_result") or {} for p in parts]
        name = (agent.get("model_info") or {}).get("name") or "unknown"
        raised = [x["exception_info"] for x in (r, *steps) if x.get("exception_info")]
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        valid = r.get("reward_valid", bool(rewards))
        e = Episode(
            task_id=r["task_name"],
            harness=harness or agent["name"],
            status=raised[0]["exception_type"] if raised else "completed",
            state_ok=_choose(rewards, score, "reward", file) >= passing if valid else None,
            cost_usd=_total(u.get("cost_usd") for u in used),
            latency_s=_total(_seconds(p.get("agent_execution")) for p in parts),
            input_tokens=_total(u.get("n_input_tokens") for u in used),
            output_tokens=_total(u.get("n_output_tokens") for u in used),
            models=sorted({m for u in used for m in u.get("model_usage") or {}} or {name}),
            infra_error=not valid,
            extra={"trial": r["trial_name"], "version": agent.get("version"), "rewards": rewards},
        )
        if not valid:
            why = raised[0] if raised else {"exception_type": "no reward", "exception_message": ""}
            e.error = f"{why['exception_type']}: {why['exception_message']}"[:300]
        if model in (None, name):
            versions[e.harness].add(str(agent.get("version")))
        tags = (r["source"],) if r.get("source") else ()
        task = Task(e.task_id, {"checksum": r["task_checksum"]}, (state(),), tags=tags)
        rows.append(((r.get("started_at") or "", len(rows)), name, task, e))
    for name, found in versions.items():
        if len(found) > 1:
            raise ValueError(
                f"{name!r} ran in versions {', '.join(sorted(found))}; import each one under"
                " its own name with harness="
            )
    return _collect("harbor", rows, model, path)


def from_inspect(
    path: Path | str,
    *,
    harness: str | None = None,
    model: str | None = None,
    score: str | None = None,
    passing: float = 1.0,
) -> Imported:
    """The samples of an Inspect log, ``.eval`` or ``.json``, or of a folder of logs.

    A run passes when its score is at least ``passing``, with C, P and I as 1, 0.5 and 0.
    ``score`` names the scorer when there are several. The harness is the solver, or what
    you pass as ``harness``. Model calls that a scorer made do not count as the harness's.
    A sample that raised an error is an infrastructure error. ``model`` selects one when
    the folder has several."""
    rows: list[Row] = []
    known = set()
    root = Path(path)
    files = [root] if root.is_file() else sorted(root.rglob("*"))
    for file in files:
        if file.suffix not in (".eval", ".json"):
            continue
        for log, s in _inspect_samples(file):
            spec = log["eval"]
            if s.get("uuid") in known:  # a retried evaluation copies its finished samples
                continue
            known.update({s["uuid"]} if s.get("uuid") else ())
            steps = "+".join(p["solver"] for p in (log.get("plan") or {}).get("steps", ()))
            e = _inspect_episode(s)
            e.task_id = f"{spec['task']}/{s['id']}"
            e.harness = harness or spec.get("solver") or steps
            scores = {k: v["value"] for k, v in (s.get("scores") or {}).items()}
            if not e.infra_error:
                e.state_ok = _choose(scores, score, "", file) >= passing
            question = s["input"]
            if isinstance(question, list):  # each log gives its messages new ids
                question = [[m["role"], m["content"]] for m in question]
            task = Task(
                e.task_id,
                {"input": question, "target": s.get("target")},
                (state(),),
                tags=(spec["task"],),
            )
            rows.append(((spec.get("created") or "", s["epoch"]), spec["model"], task, e))
    return _collect("inspect", rows, model, path)


def _inspect_samples(file: Path) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Each sample of a log with the log's header."""
    if file.suffix == ".json":
        log = json.loads(file.read_text(encoding="utf-8"))
        if isinstance(log, dict) and "eval" in log:
            for s in log.get("samples") or []:
                yield log, s
        return
    with zipfile.ZipFile(file) as z:
        try:
            log = json.loads(z.read("header.json"))
            for name in z.namelist():
                if name.startswith("samples/"):
                    yield log, json.loads(z.read(name))
        except KeyError:
            raise ValueError(f"{file} has no header.json: the evaluation did not finish") from None
        except NotImplementedError:
            raise ValueError(
                f"{file} is compressed with zstd, which Python reads from version 3.14; convert"
                " it with `inspect log convert --to json`"
            ) from None


def _inspect_episode(s: Mapping[str, Any]) -> Episode:
    events = s.get("events") or []
    calls, actions, models = [], [], set()
    for ev in events:
        if ev["event"] == "span_begin" and ev.get("type") == "scorers":
            break  # what follows is the work of the scorers
        if ev["event"] == "model" and not ev.get("error"):
            calls.append((ev.get("output") or {}).get("usage") or {})
            models.add(ev["model"])
        elif ev["event"] == "tool":
            actions.append(Action(ev["function"], ev["arguments"]))
    usage = calls if events else list((s.get("model_usage") or {}).values())
    cached = ("input_tokens_cache_read", "input_tokens_cache_write")
    limit, error = s.get("limit"), s.get("error")
    return Episode(
        task_id="",
        status=f"{limit['type']} limit" if limit else "error" if error else "completed",
        reply=(s.get("output") or {}).get("completion"),
        actions=actions if events else None,
        cost_usd=_total(u.get("total_cost") for u in usage),
        latency_s=s.get("working_time") or s.get("total_time"),
        input_tokens=_total(
            u["input_tokens"] + sum(u.get(k) or 0 for k in cached) if "input_tokens" in u else None
            for u in usage
        ),
        output_tokens=_total(u.get("output_tokens") for u in usage),
        model_calls=len(calls) if events else None,
        models=sorted(models),
        error=error["message"][:300] if error else None,
        infra_error=bool(error),
    )


def _choose(scores: Mapping[str, Any], name: str | None, usual: str, file: Path) -> float:
    """One number out of the scores of a run."""
    if name is None:
        name = usual if usual in scores else next(iter(scores), "") if len(scores) == 1 else None
    if name not in scores:
        raise ValueError(f"{file}: choose one with score=; it has {', '.join(sorted(scores))}")
    value = scores[name]
    value = INSPECT_VALUES.get(value, value) if isinstance(value, str) else value
    if not isinstance(value, int | float):
        raise ValueError(f"{file}: the score {name!r} is not one number: {value!r}")
    return value


def _total[N: int | float](values: Iterable[N | None]) -> N | None:
    """The sum; unknown when any part of it is."""
    known = list(values)
    parts = [v for v in known if v is not None]
    return sum(parts[1:], parts[0]) if parts and len(parts) == len(known) else None


def _seconds(timing: Mapping[str, str] | None) -> float | None:
    if not timing or not timing.get("started_at") or not timing.get("finished_at"):
        return None
    start, end = (datetime.fromisoformat(timing[k]) for k in ("started_at", "finished_at"))
    return (end - start).total_seconds()


def _collect(tool: str, rows: list[Row], model: str | None, path: Path | str) -> Imported:
    models = sorted({name for _, name, _, _ in rows})
    if model is None and len(models) > 1:
        raise ValueError(f"{path} has several models, choose one with model=: {', '.join(models)}")
    rows = [row for row in rows if row[1] == (model or row[1])]
    if not rows:
        raise ValueError(f"no {tool} runs under {path}" + (f" with model {model}" if model else ""))
    tasks: dict[str, Task] = {}
    trials: Counter[tuple[str, str]] = Counter()
    for _, _, task, e in sorted(rows, key=lambda row: row[0]):
        if tasks.setdefault(task.id, task).input != task.input:
            raise ValueError(f"task {task.id!r} changed between trials; import each version alone")
        e.trial = trials[e.harness, e.task_id]
        trials[e.harness, e.task_id] += 1
    episodes = sorted((e for *_, e in rows), key=lambda e: (e.task_id, e.harness, e.trial))
    usecase = UseCase(tool, [tasks[t] for t in sorted(tasks)])
    return usecase, episodes, {"model": rows[0][1]}
