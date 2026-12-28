"""Read runs that another tool made: Harbor jobs and Inspect logs.

Both functions return a use case, its episodes and what was held fixed, which is what
save_run() takes: ``save_run(*from_harbor("jobs/today"), out="runs/today")``. The use case
has one check per task, the score of the tool. To check more, such as actions that must
never happen, grade the episodes with a UseCase of your own.

The comparison records the passing threshold and the scorer that supplied each task's
score, even when the tool picked the scorer automatically.

One name must mean one harness: two versions or two settings of an agent are refused, until
you import each one alone and name it with ``harness``. A change that the tool did not record,
such as an edited prompt file, cannot be seen here.
"""

from __future__ import annotations

import json
import warnings
import zipfile
from collections import Counter, defaultdict
from collections.abc import Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from datetime import datetime
from importlib import import_module
from math import isnan
from pathlib import Path
from typing import Any, NamedTuple

from heldfixed.core import Action, Episode, Task, state
from heldfixed.usecase import UseCase

Imported = tuple[UseCase, list[Episode], dict[str, Any]]
# What Harbor records of an agent and its environment that does not change what the agent does.
# The name of the agent, its model and the endpoint are compared on their own.
HARBOR_FREE = {
    *("name", "model_name", "base_url", "model_api_key_name", "skip_model_parsing"),
    *("n_concurrent", "concurrency_group", "override_setup_timeout_sec"),
    *("include_logs", "exclude_logs"),
    *("type", "delete", "force_build", "stream", "record"),
    *("cpu_enforcement_policy", "memory_enforcement_policy"),
}
# The words that Inspect counts as numbers.
INSPECT_WORDS = {"C": 1.0, "P": 0.5, "I": 0.0, "N": 0.0}
INSPECT_WORDS |= {"yes": 1.0, "true": 1.0, "no": 0.0, "false": 0.0}
# Settings that change how Inspect calls a model, and not what the model answers.
TRANSPORT = {"max_connections", "max_retries", "timeout", "attempt_timeout"}
NOT_RUN = ("approval", "parsing")  # errors of a tool call that Inspect did not carry out


class _Run(NamedTuple):
    file: Path
    started: tuple[float, int]  # the trials of a task are numbered in this order
    model: dict[str, Any]  # its name and settings, which must be held fixed
    settings: dict[str, Any]  # of the harness
    limits: dict[str, Any]  # of the task; another task may have others
    commit: str | None  # of the code that ran
    task: Task
    episode: Episode
    score: str | None  # resolved reward or scorer name, if the trial was graded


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
    runs: dict[Any, _Run] = {}
    trials: set[Path] = set()
    # The upper folders first: a file inside the folder of a trial was left by its agent.
    for file in sorted(Path(path).rglob("result.json"), key=lambda f: (len(f.parts), f)):
        if not trials.isdisjoint(file.parents):
            continue
        with _named(file):
            r = json.loads(file.read_text(encoding="utf-8"))
            if "task_name" not in r:  # the summary of a job
                continue
            trials.add(file.parent)
            config = r.get("config") or {}
            # A trial that Harbor graded again is a copy with the id of the first one.
            key = (config.get("source_trial") or {}).get("trial_id") or r.get("id") or file
            if key in runs:
                raise ValueError(
                    f"it is the same run as {runs[key].file}, graded again or copied; import one"
                    " of the two alone"
                )
            e, selected = _harbor_episode(r, score, passing)
            e.harness = harness or r["agent_info"]["name"]
            provider = (r["agent_info"].get("model_info") or {}).get("provider")
            held = {"model": _harbor_model(r), "provider": provider}
            held["base_url"] = (config.get("agent") or {}).get("base_url")
            tags = (r["source"],) if r.get("source") else ()
            task = Task(e.task_id, {"checksum": r["task_checksum"]}, (state(),), tags=tags)
            started = (_when(r.get("started_at")), len(runs))
            runs[key] = _Run(file, started, held, _harbor_settings(r), {}, None, task, e, selected)
    return _collect("harbor", list(runs.values()), model, path, passing)


def _harbor_settings(r: Mapping[str, Any]) -> dict[str, Any]:
    config = r.get("config") or {}
    agent, environment = dict(config.get("agent") or {}), config.get("environment") or {}
    settings = dict(agent.pop("kwargs", None) or {})
    settings |= {k: v or None for k, v in agent.items() if k not in HARBOR_FREE}
    settings |= {
        f"environment.{k}": v or None for k, v in environment.items() if k not in HARBOR_FREE
    }
    for k in ("extra_instructions", "extra_instruction_paths", "user_agent"):
        settings[k] = config.get(k) or None
    times = config.get("agent_timeout_multiplier") or config.get("timeout_multiplier")
    settings["timeout_multiplier"] = times or 1.0
    return settings | {k: r["agent_info"].get(k) for k in ("name", "version")}


def _harbor_model(r: Mapping[str, Any]) -> str:
    return (r["agent_info"].get("model_info") or {}).get("name") or "unknown"


def _harbor_episode(
    r: Mapping[str, Any], score: str | None, passing: float
) -> tuple[Episode, str | None]:
    steps = r.get("step_results") or []
    parts = [r] if r.get("agent_result") else steps
    used = [p.get("agent_result") or {} for p in parts]
    raised = [x["exception_info"] for x in (r, *steps) if x.get("exception_info")]
    rewards = (r.get("verifier_result") or {}).get("rewards") or {}
    valid = r.get("reward_valid", bool(rewards))
    selected, value = _choose(rewards, score, "reward") if valid else (score, None)
    e = Episode(
        task_id=r["task_name"],
        status=raised[0]["exception_type"] if raised else "completed",
        state_ok=_passes(value, passing),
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
    return e, selected


def from_inspect(
    path: Path | str,
    *,
    harness: str | None = None,
    model: str | None = None,
    score: str | None = None,
    passing: float = 1.0,
) -> Imported:
    """The samples of an Inspect log, ``.eval`` or ``.json``, or of a folder of logs.

    A run passes when its score is at least ``passing``, with C, P and I as 1, 0.5 and 0; it
    is undecided when the scorer gave no score. ``score`` names the scorer when there are
    several. The harness is the solver, or what you pass as ``harness``. The calls and the
    time of a scorer do not count as the harness's. A sample that raised an error or that you
    invalidated is an infrastructure error, unless a retry replaced it. ``model`` selects one
    when the folder has several."""
    runs: dict[tuple[Any, ...], _Run] = {}
    root = Path(path)
    for file in [root] if root.is_file() else sorted(root.rglob("*")):
        if file.suffix not in (".eval", ".json"):
            continue
        with _named(file):
            for log, s in _inspect_samples(file):
                run = _inspect_run(file, log, s, score, passing)
                if harness:
                    run.episode.harness = harness
                # A retry has the task_id of the first log. It copies the finished samples
                # and runs the others again. A log that was scored again has the same time.
                key = (log["eval"].get("task_id") or file, s["id"], s["epoch"])
                old = runs.setdefault(key, run)
                if old.started == run.started and (
                    old.episode.state_ok != run.episode.state_ok or old.score != run.score
                ):
                    raise ValueError(
                        f"sample {s['id']!r} has another score in {old.file}; import one of the"
                        " two logs alone"
                    )
                if old.started < run.started:
                    runs[key] = run
    return _collect("inspect", list(runs.values()), model, path, passing)


def _inspect_samples(file: Path) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Each sample of a log with the log's header."""
    if file.suffix == ".json":
        log = json.loads(file.read_text(encoding="utf-8"))
        if isinstance(log, dict) and "eval" in log:
            for s in log.get("samples") or []:
                yield log, s
        return
    if not hasattr(zipfile, "ZIP_ZSTANDARD"):  # before Python 3.14
        with suppress(ImportError):
            import_module("zipfile_zstd")  # Inspect installs it there, to read its own logs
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
                "it is compressed with zstd, which Python reads from version 3.14; install"
                " zipfile-zstd, or convert the log with `inspect log convert --to json"
                " --output-dir DIR LOG`"
            ) from None


def _inspect_run(
    file: Path, log: Mapping[str, Any], s: Mapping[str, Any], score: str | None, passing: float
) -> _Run:
    spec, plan = log["eval"], log.get("plan") or {}
    steps = plan.get("steps") or []
    e = _inspect_episode(s)
    e.task_id = f"{spec['task']}/{s['id']}"
    e.harness = spec.get("solver") or "+".join(p["solver"] for p in steps)
    limits = {
        k: v
        for k, v in (spec.get("config") or {}).items()
        if "_limit" in k or k in ("approval", "review", "sentinel")
    }
    limits["task_args"] = spec.get("task_args") or None
    if not e.infra_error:
        # A scorer that gave this sample no score still stands in the results of the log.
        results = (log.get("results") or {}).get("scores") or []
        scores = dict.fromkeys(x["scorer"] for x in results if "scorer" in x)
        scores |= {name: v["value"] for name, v in (s.get("scores") or {}).items()}
        score, value = _choose(scores, score, "")
        e.state_ok = _passes(value, passing)
    called = {**(spec.get("model_generate_config") or {}), **(plan.get("config") or {})}
    held = {"model": spec["model"], "base_url": spec.get("model_base_url")}
    held |= {k: spec.get(k) or None for k in ("model_args", "model_roles")}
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
    started = (_when(spec.get("created")), s["epoch"])
    commit = (spec.get("revision") or {}).get("commit")
    return _Run(file, started, held, settings, limits, commit, task, e, score)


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
    limit, error = s.get("limit"), s.get("error") or s.get("invalidation")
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
        error=(error.get("message") or error.get("reason") or "invalidated")[:300]
        if error
        else None,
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


def _choose(scores: Mapping[str, Any], name: str | None, usual: str) -> tuple[str, float | None]:
    """One score of a run, with its name. It is None when the scorer gave none."""
    if not scores:
        raise ValueError("a run has no score; score the runs before you import them")
    if name is None:
        name = usual if usual in scores else next(iter(scores)) if len(scores) == 1 else None
    if name not in scores:
        raise ValueError(f"choose one with score=; it has {', '.join(sorted(scores))}")
    value = scores[name]
    if isinstance(value, str):
        value = INSPECT_WORDS.get(value, INSPECT_WORDS.get(value.lower(), value))
        with suppress(ValueError):
            value = float(value)
    if not isinstance(value, int | float | None):
        raise ValueError(f"the score {name!r} is not one number: {value!r}")
    return name, value


def _passes(value: float | None, passing: float) -> bool | None:
    """Undecided without a score. Inspect writes NaN when it has none."""
    return None if value is None or isnan(value) else value >= passing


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


def _scorer(runs: list[_Run]) -> str | dict[str, str] | None:
    """The scorer, or the scorer of each task where they differ. All trials and harnesses must
    use the same one for a given task. A task that no trial graded is left out: a harness whose
    environment did not start was not scored in another way."""
    by_task: dict[str, str] = {}
    for run in runs:
        task = run.task.id
        if run.score is not None and by_task.setdefault(task, run.score) != run.score:
            raise ValueError(
                f"{run.episode.harness!r} ran with different settings (score) for task {task!r}"
            )
    names = set(by_task.values())
    return by_task if len(names) > 1 else next(iter(names), None)


def _collect(
    tool: str, runs: list[_Run], model: str | None, path: Path | str, passing: float
) -> Imported:
    models = sorted({run.model["model"] for run in runs})
    if model is None and len(models) > 1:
        raise ValueError(f"{path} has several models, choose one with model=: {', '.join(models)}")
    runs = [run for run in runs if run.model["model"] == (model or run.model["model"])]
    if not runs:
        raise ValueError(f"no {tool} runs under {path}" + (f" with model {model}" if model else ""))
    if differ := _differ(run.model for run in runs):
        raise ValueError(f"the model settings under {path} are not held fixed ({differ})")
    same: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    commits: defaultdict[str, set[str]] = defaultdict(set)
    for run in runs:
        name = run.episode.harness
        same[name, ""].append(run.settings)
        same[name, run.task.id].append(run.limits)
        commits[name] |= {run.commit} if run.commit else set()
    for name, found in commits.items():
        if len(found) > 1:
            warnings.warn(
                f"{name!r} ran at different commits ({', '.join(sorted(found))}); if it changed"
                " between them, import each one alone, under its own name with harness=",
                stacklevel=3,
            )
    for (name, _), settings in same.items():
        if differ := _differ(settings):
            raise ValueError(
                f"{name!r} ran with different settings ({differ}); import each one alone, under"
                " its own name with harness="
            )
    tasks: dict[str, Task] = {}
    trials: Counter[tuple[str, str]] = Counter()
    for run in sorted(runs, key=lambda run: run.started):
        task, e = run.task, run.episode
        if tasks.setdefault(task.id, task).input != task.input:
            raise ValueError(f"task {task.id!r} changed between trials; import each version alone")
        e.trial = trials[e.harness, e.task_id]
        trials[e.harness, e.task_id] += 1
    episodes = sorted((r.episode for r in runs), key=lambda e: (e.task_id, e.harness, e.trial))
    usecase = UseCase(tool, [tasks[t] for t in sorted(tasks)])
    frozen = {k: v for k, v in runs[0].model.items() if v is not None}
    frozen.update(score=_scorer(runs), passing=passing)
    return usecase, episodes, frozen


def _differ(settings: Iterable[Mapping[str, Any]]) -> str:
    """The names of the settings that are not the same everywhere."""
    first, *others = settings
    names = {k for s in others for k in first.keys() | s.keys() if first.get(k) != s.get(k)}
    return ", ".join(sorted(names))
