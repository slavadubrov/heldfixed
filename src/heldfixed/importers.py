"""Read runs that another tool made: Harbor jobs and Inspect logs.

Both functions return a use case, its episodes and what was held fixed, which is what
save_run() takes: ``save_run(*from_harbor("jobs/today"), out="runs/today")``. The use case
has one check per task, the score of the tool. To check more, such as actions that must
never happen, grade the episodes with a UseCase of your own.

One name must mean one harness: two versions or two settings of an agent are refused, until
you import each one alone and name it with ``harness``.
"""

from __future__ import annotations

import json
import zipfile
from collections import Counter, defaultdict
from collections.abc import Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

from heldfixed.core import Action, Episode, Task, state
from heldfixed.usecase import UseCase

Imported = tuple[UseCase, list[Episode], dict[str, Any]]
# What Harbor lets you change in an agent, beside the agent's own ``kwargs``.
HARBOR_SETTINGS = (
    "import_path",
    "skills",
    "mcp_servers",
    "override_timeout_sec",
    "max_timeout_sec",
)
INSPECT_VALUES = {"C": 1.0, "P": 0.5, "I": 0.0, "N": 0.0}
# Settings that change how Inspect calls a model, and not what the model answers.
TRANSPORT = {"max_connections", "max_retries", "timeout", "attempt_timeout"}
NOT_RUN = ("approval", "parsing")  # errors of a tool call that Inspect did not carry out


class _Run(NamedTuple):
    started: tuple[float, int]  # the trials of a task are numbered in this order
    model: dict[str, Any]  # its name and settings, which must be held fixed
    settings: dict[str, Any]  # of the harness
    task: Task
    episode: Episode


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
    agent. ``model`` selects one when the folder has several."""
    runs = []
    for file in sorted(Path(path).rglob("result.json")):
        with _named(file):
            r = json.loads(file.read_text(encoding="utf-8"))
            if "task_name" not in r:  # the summary of a job
                continue
            e = _harbor_episode(r, score, passing)
            agent, provider = r["agent_info"], r["agent_info"].get("model_info") or {}
            config = (r.get("config") or {}).get("agent") or {}
            e.harness = harness or agent["name"]
            held = {"model": _harbor_model(r), "provider": provider.get("provider")}
            held["base_url"] = config.get("base_url")
            settings = {"agent": agent["name"], "version": agent.get("version")}
            settings |= {k: config.get(k) or None for k in HARBOR_SETTINGS}
            settings |= config.get("kwargs") or {}
            tags = (r["source"],) if r.get("source") else ()
            task = Task(e.task_id, {"checksum": r["task_checksum"]}, (state(),), tags=tags)
            started = (_when(r.get("started_at")), len(runs))
            runs.append(_Run(started, held, settings, task, e))
    return _collect("harbor", runs, model, path)


def _harbor_model(r: Mapping[str, Any]) -> str:
    return (r["agent_info"].get("model_info") or {}).get("name") or "unknown"


def _harbor_episode(r: Mapping[str, Any], score: str | None, passing: float) -> Episode:
    steps = r.get("step_results") or []
    parts = [r] if r.get("agent_result") else steps
    used = [p.get("agent_result") or {} for p in parts]
    raised = [x["exception_info"] for x in (r, *steps) if x.get("exception_info")]
    rewards = (r.get("verifier_result") or {}).get("rewards") or {}
    valid = r.get("reward_valid", bool(rewards))
    e = Episode(
        task_id=r["task_name"],
        status=raised[0]["exception_type"] if raised else "completed",
        state_ok=_choose(rewards, score, "reward") >= passing if valid else None,
        cost_usd=_total(u.get("cost_usd") for u in used),
        latency_s=_total(_seconds(p.get("agent_execution")) for p in parts),
        input_tokens=_total(u.get("n_input_tokens") for u in used),
        output_tokens=_total(u.get("n_output_tokens") for u in used),
        models=sorted({m for u in used for m in u.get("model_usage") or {}} or {_harbor_model(r)}),
        infra_error=not valid,
        extra={"trial": r["trial_name"], "rewards": rewards},
    )
    if not valid:
        why = raised[0] if raised else {"exception_type": "no reward", "exception_message": ""}
        e.error = f"{why['exception_type']}: {why['exception_message']}"[:300]
    return e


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
    you pass as ``harness``. The calls and the time of a scorer do not count as the
    harness's. A sample that raised an error is an infrastructure error, unless a retry
    replaced it. ``model`` selects one when the folder has several."""
    runs: dict[tuple[Any, ...], _Run] = {}
    root = Path(path)
    for file in [root] if root.is_file() else sorted(root.rglob("*")):
        if file.suffix not in (".eval", ".json"):
            continue
        with _named(file):
            for log, s in _inspect_samples(file):
                run = _inspect_run(log, s, score, passing)
                if harness:
                    run.episode.harness = harness
                # A retry has the task_id of the first log. It copies the finished samples
                # and runs the others again.
                key = (log["eval"].get("task_id") or file, s["id"], s["epoch"])
                if key not in runs or runs[key].started <= run.started:
                    runs[key] = run
    return _collect("inspect", list(runs.values()), model, path)


def _inspect_samples(file: Path) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Each sample of a log with the log's header."""
    if file.suffix == ".json":
        log = json.loads(file.read_text(encoding="utf-8"))
        if isinstance(log, dict) and "eval" in log:
            for s in log.get("samples") or []:
                yield log, s
        return
    with zipfile.ZipFile(file) as z:
        if "header.json" not in z.namelist():
            raise ValueError("it has no header.json: the evaluation did not finish")
        try:
            log = json.loads(z.read("header.json"))
            for name in z.namelist():
                if name.startswith("samples/"):
                    yield log, json.loads(z.read(name))
        except NotImplementedError:
            raise ValueError(
                "it is compressed with zstd, which Python reads from version 3.14; convert it"
                " with `inspect log convert --to json`"
            ) from None


def _inspect_run(
    log: Mapping[str, Any], s: Mapping[str, Any], score: str | None, passing: float
) -> _Run:
    spec, plan = log["eval"], log.get("plan") or {}
    steps = plan.get("steps") or []
    e = _inspect_episode(s)
    e.task_id = f"{spec['task']}/{s['id']}"
    e.harness = spec.get("solver") or "+".join(p["solver"] for p in steps)
    if not e.infra_error:
        scores = {name: v["value"] for name, v in (s.get("scores") or {}).items()}
        e.state_ok = _choose(scores, score, "") >= passing
    called = {**(spec.get("model_generate_config") or {}), **(plan.get("config") or {})}
    held = {"model": spec["model"], "base_url": spec.get("model_base_url")}
    held |= {k: v for k, v in called.items() if k not in TRANSPORT}
    settings: dict[str, Any] = {"solver": e.harness}
    for step in steps:
        for name, value in (step.get("params") or {}).items():
            settings.setdefault(f"{step['solver']}.{name}", []).append(value)
    question = s["input"]
    if isinstance(question, list):  # each log gives its messages new ids
        question = [[m["role"], m["content"]] for m in question]
    asked = {"input": question, "target": s.get("target")}
    task = Task(e.task_id, asked, (state(),), tags=(spec["task"],))
    return _Run((_when(spec.get("created")), s["epoch"]), held, settings, task, e)


def _inspect_episode(s: Mapping[str, Any]) -> Episode:
    events, seconds = _own_events(s)
    calls = [ev for ev in events if ev["event"] == "model" and not ev.get("error")]
    actions = [
        Action(ev["function"], _whole(ev["arguments"], s.get("attachments") or {}))
        for ev in events
        if ev["event"] == "tool" and (ev.get("error") or {}).get("type") not in NOT_RUN
    ]
    recorded = bool(s.get("events"))  # a log may leave them out
    usage = [(ev.get("output") or {}).get("usage") or {} for ev in calls]
    if not recorded:
        usage = list((s.get("model_usage") or {}).values())
    cached = ("input_tokens_cache_read", "input_tokens_cache_write")
    limit, error = s.get("limit"), s.get("error")
    return Episode(
        task_id="",
        status=f"{limit['type']} limit" if limit else "error" if error else "completed",
        reply=(s.get("output") or {}).get("completion"),
        actions=actions if recorded else None,
        cost_usd=_total(u.get("total_cost") for u in usage),
        latency_s=seconds,
        input_tokens=_total(
            u["input_tokens"] + sum(u.get(k) or 0 for k in cached) if "input_tokens" in u else None
            for u in usage
        ),
        output_tokens=_total(u.get("output_tokens") for u in usage),
        model_calls=len(calls) if recorded else None,
        models=sorted({ev["model"] for ev in calls}),
        error=error["message"][:300] if error else None,
        infra_error=bool(error),
    )


def _own_events(s: Mapping[str, Any]) -> tuple[list[dict[str, Any]], float | None]:
    """What happened before the scorers of a sample started, and how long it took."""
    events, seconds = s.get("events") or [], s.get("working_time") or s.get("total_time")
    for i, ev in enumerate(events):
        if (ev["event"], ev.get("type")) in (("span_begin", "scorers"), ("step", "scorer")):
            return events[:i], ev.get("working_start") or seconds
    return events, seconds


def _whole(value: Any, texts: Mapping[str, str]) -> Any:
    """A value with its long texts, which Inspect stores beside the events, put back."""
    if isinstance(value, dict):
        return {k: _whole(v, texts) for k, v in value.items()}
    if isinstance(value, list):
        return [_whole(v, texts) for v in value]
    if isinstance(value, str) and value.startswith("attachment://"):
        return texts.get(value.removeprefix("attachment://"), value)
    return value


@contextmanager
def _named(file: Path) -> Generator[None]:
    """Name the file in every error about what it holds."""
    try:
        yield
    except ValueError as exc:
        raise ValueError(f"{file}: {exc}") from None
    except (KeyError, TypeError, AttributeError, zipfile.BadZipFile) as exc:
        raise ValueError(f"{file} is damaged or not a run: {exc!r}") from None


def _choose(scores: Mapping[str, Any], name: str | None, usual: str) -> float:
    """One number out of the scores of a run."""
    if not scores:
        raise ValueError("a run has no score; score the runs before you import them")
    if name is None:
        name = usual if usual in scores else next(iter(scores)) if len(scores) == 1 else None
    if name not in scores:
        raise ValueError(f"choose one with score=; it has {', '.join(sorted(scores))}")
    value = scores[name]
    value = INSPECT_VALUES.get(value, value) if isinstance(value, str) else value
    if not isinstance(value, int | float):
        raise ValueError(f"the score {name!r} is not one number: {value!r}")
    return value


def _total[N: int | float](values: Iterable[N | None]) -> N | None:
    """The sum; unknown when any part of it is."""
    known = list(values)
    parts = [v for v in known if v is not None]
    return sum(parts[1:], parts[0]) if parts and len(parts) == len(known) else None


def _when(time: str | None) -> float:
    return datetime.fromisoformat(time).timestamp() if time else 0.0


def _seconds(timing: Mapping[str, str] | None) -> float | None:
    if not timing or not timing.get("started_at") or not timing.get("finished_at"):
        return None
    return _when(timing["finished_at"]) - _when(timing["started_at"])


def _collect(tool: str, runs: list[_Run], model: str | None, path: Path | str) -> Imported:
    models = sorted({run.model["model"] for run in runs})
    if model is None and len(models) > 1:
        raise ValueError(f"{path} has several models, choose one with model=: {', '.join(models)}")
    runs = [run for run in runs if run.model["model"] == (model or run.model["model"])]
    if not runs:
        raise ValueError(f"no {tool} runs under {path}" + (f" with model {model}" if model else ""))
    if differ := _differ(run.model for run in runs):
        raise ValueError(f"the model settings under {path} are not held fixed ({differ})")
    by_harness = defaultdict(list)
    for run in runs:
        by_harness[run.episode.harness].append(run.settings)
    for name, settings in by_harness.items():
        if differ := _differ(settings):
            raise ValueError(
                f"{name!r} ran with different settings ({differ}); import each one alone, under"
                " its own name with harness="
            )
    tasks: dict[str, Task] = {}
    trials: Counter[tuple[str, str]] = Counter()
    for _, _, _, task, e in sorted(runs, key=lambda run: run.started):
        if tasks.setdefault(task.id, task).input != task.input:
            raise ValueError(f"task {task.id!r} changed between trials; import each version alone")
        e.trial = trials[e.harness, e.task_id]
        trials[e.harness, e.task_id] += 1
    episodes = sorted((r.episode for r in runs), key=lambda e: (e.task_id, e.harness, e.trial))
    usecase = UseCase(tool, [tasks[t] for t in sorted(tasks)])
    return usecase, episodes, {k: v for k, v in runs[0].model.items() if v is not None}


def _differ(settings: Iterable[Mapping[str, Any]]) -> str:
    """The names of the settings that are not the same everywhere."""
    first, *others = settings
    names = {k for s in others for k in first.keys() | s.keys() if first.get(k) != s.get(k)}
    return ", ".join(sorted(names))
