"""Run harnesses on a use case with everything except the harness held fixed.

An adapter connects one harness to the evaluator: it runs a list of tasks once and returns
or yields one Episode per task, built from what the environment recorded. The runner
alternates the harnesses inside each trial, saves every episode as soon as it exists, and
writes a manifest that says what was held fixed.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from copy import deepcopy
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

from heldfixed.core import Episode, Grade, Task, state
from heldfixed.metrics import by_harness
from heldfixed.usecase import UseCase

# (tasks, trial) -> one episode per task. A generator is best: each episode it yields is
# saved at once, and an error on a later task does not lose it.
Adapter = Callable[[list[Task], int], Iterable[Episode]]
Key = tuple[str, int, str]  # harness, trial, task id

EPISODES, MANIFEST = "episodes.jsonl", "manifest.json"
RAISED = "adapter raised "  # how the error of a run begins when its adapter raised
EVALUATOR = f"heldfixed {version('heldfixed')}"


def fingerprint(tasks: Iterable[Task]) -> str:
    """Hash of task ids, inputs, splits, check names and critical flags. Results compare
    only when their fingerprints match: a changed check makes a different evaluation."""
    h = hashlib.sha256()
    for t in sorted(tasks, key=lambda t: t.id):
        row = [t.id, t.split, stored_input(t), [(c.name, c.critical) for c in t.checks]]
        h.update(json.dumps(row, sort_keys=True).encode())
    return h.hexdigest()[:16]


def stored_input(task: Task) -> Any:
    """The input of a task as JSON holds it, the same in every process."""

    def store(value: Any) -> Any:
        if isinstance(value, set | frozenset):  # its order changes with every start of Python
            return sorted(value, key=repr)
        text = str(value)
        if " at 0x" in text or "..." in text:  # an address in memory, or a shortened array
            raise ValueError(f"task {task.id!r}: the input holds {text}; use data in its place")
        return text

    try:
        return json.loads(json.dumps(task.input, default=store))
    except TypeError as exc:  # a key of a dict that JSON does not have, such as a tuple
        raise ValueError(f"task {task.id!r}: {exc}") from None


def run(
    usecase: UseCase,
    harnesses: Mapping[str, Adapter],
    *,
    trials: int,
    frozen: Mapping[str, Any],
    split: str = "dev",
    out: Path | str | None = None,
    resume: bool = False,
) -> list[Episode]:
    """Run every harness ``trials`` times on the tasks of one split.

    ``frozen`` names what must not change between the harnesses you compare: at least the
    model, and usually its endpoint and sampling settings. The harness that goes first
    changes with every trial, so a number of trials that is a multiple of the number of
    harnesses gives each one every position equally often.

    ``out`` is a folder for the episodes and the manifest. With ``resume=True`` a run that
    stopped continues there: it runs the tasks that are missing and the ones that ended in
    an infrastructure error, never one that failed. More trials may be added this way."""
    if not frozen.get("model"):
        raise ValueError("frozen must name the model")
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    if not harnesses:
        raise ValueError("at least one harness is required")
    if resume and out is None:
        raise ValueError("resume needs a folder: pass out=")
    tasks = usecase.split(split)
    if not tasks:
        raise ValueError(f"no tasks in split {split!r}")
    names = list(harnesses)
    manifest: dict[str, Any] = {
        **_held_fixed(usecase, split, frozen),
        "harnesses": names,
        "trials": trials,
        "evaluator": EVALUATOR,
        "started": _now(),
    }
    done: dict[Key, Episode] = {}
    folder = None if out is None else Path(out)
    if folder is not None:
        done = _open(folder, manifest, resume)
        names = manifest["harnesses"]
    warned: set[str] = set()
    # Line by line: every episode is on disk as soon as it is written.
    with open(folder / EPISODES, "a", 1, "utf-8") if folder else nullcontext() as file:
        for trial in range(trials):
            start = trial % len(names)
            for name in names[start:] + names[:start]:
                todo = [t for t in tasks if (name, trial, t.id) not in done]
                for e in _observe(name, harnesses[name], todo, trial, warned) if todo else ():
                    done[name, trial, e.task_id] = e
                    if file:
                        file.write(_line(e))
    episodes = [done[name, trial, t.id] for trial in range(trials) for name in names for t in tasks]
    if folder is not None:
        _write(episodes, folder)
        _replace(folder / MANIFEST, [json.dumps({**manifest, "finished": _now()}, indent=2) + "\n"])
    return episodes


def _open(folder: Path, manifest: dict[str, Any], resume: bool) -> dict[Key, Episode]:
    """Start a run in ``folder``, or read the finished part of the one that is there."""
    text = json.dumps(manifest, indent=2) + "\n"  # an unsaveable setup fails here
    done: dict[Key, Episode] = {}
    if (folder / MANIFEST).exists():
        if not resume:
            raise ValueError(
                f"{folder} already holds a run; pass resume=True to continue it, or choose"
                " another folder"
            )
        old = read_manifest(folder)
        if old.get("imported"):
            raise ValueError(f"{folder} holds runs that run() did not make and cannot continue")
        comparable(old, manifest)
        if set(old["harnesses"]) != set(manifest["harnesses"]):
            raise ValueError(f"{folder} holds a run of other harnesses: {old['harnesses']}")
        if old["trials"] > manifest["trials"]:
            raise ValueError(f"{folder} holds a run of {old['trials']} trials; ask for as many")
        manifest |= {key: old[key] for key in ("harnesses", "started")}
        path = folder / EPISODES
        whole = path.read_text(encoding="utf-8") if path.exists() else ""
        # A line without its end is a write that the interruption cut.
        kept = _parse(whole[: whole.rfind("\n") + 1], path)
        done = {_key(e): e for e in kept if not e.infra_error}
        repeated = Counter(e.harness for e in kept if e.infra_error)
        manifest["resumed"] = [*old.get("resumed", []), {"at": _now(), "repeated": repeated}]
        text = json.dumps(manifest, indent=2) + "\n"
    elif (folder / EPISODES).exists():
        raise ValueError(f"{folder} holds episodes and no manifest; choose another folder")
    folder.mkdir(parents=True, exist_ok=True)
    _replace(folder / MANIFEST, [text])  # first: episodes without it cannot be continued
    _write(done.values(), folder)
    return done


def _observe(
    name: str, adapter: Adapter, tasks: list[Task], trial: int, warned: set[str]
) -> Iterator[Episode]:
    """One clean episode per task. A task without one is recorded as an infrastructure
    error, not dropped. When a generator raises, that is its first unfinished task, and the
    others run one at a time: a task that always raises must not stop the ones behind it. A
    function that raises has returned nothing, so there every task runs alone."""
    waiting, error, unclear = {t.id: t for t in tasks}, "", False
    results: Any
    try:
        results = adapter(deepcopy(tasks), trial)
    except BaseException as exc:
        results, unclear = [_raised(exc)], len(tasks) > 1
    if not isinstance(results, Iterable):
        raise TypeError(f"harness {name!r} returned {results!r}, not its episodes")
    for e in _and_error(results):
        if isinstance(e, BaseException):
            error = f"{RAISED}{e!r}"[:300]
            break
        if not isinstance(e, Episode):
            raise TypeError(f"harness {name!r} returned {e!r}, not an Episode")
        if e.task_id not in waiting:
            raise ValueError(
                f"harness {name!r} returned a second or unrequested episode {e.task_id}"
            )
        del waiting[e.task_id]
        yield _clean(e, name, trial)
    if error and name not in warned:  # a bug in an adapter must not pass as a low score
        warned.add(name)
        warnings.warn(
            f"harness {name!r}: {error}; a task that raises counts as an infrastructure error,"
            " and the others that are left run one at a time",
            stacklevel=3,
        )
    left = list(waiting.values())
    lost = [] if unclear else left[:1] if error else left
    for t in lost:
        why = error or "no episode returned"
        yield Episode(t.id, name, trial, status="error", infra_error=True, error=why)
    for t in left[len(lost) :]:
        yield from _observe(name, adapter, [t], trial, warned)


def _and_error(results: Iterable[Any]) -> Iterator[Any]:
    """The results, and last the exception that stopped them."""
    try:
        yield from results
    except BaseException as exc:
        yield _raised(exc)


def _raised(exc: BaseException) -> BaseException:
    """What a harness raised, as the result of its run. sys.exit() and a cancelled task of
    asyncio are no Exception, and they end the harness too. Only Ctrl-C ends the evaluation."""
    if isinstance(exc, KeyboardInterrupt | GeneratorExit):
        raise exc
    return exc


def _clean(e: Episode, name: str, trial: int) -> Episode:
    """The episode as load() would return it, so that a result is graded the same before
    and after it is saved. The adapter may go on changing its own object."""
    try:
        return Episode.from_dict(json.loads(_line(e)) | {"harness": name, "trial": trial})
    except (TypeError, ValueError) as exc:
        exc.add_note(f"in the episode of harness {name!r}, task {e.task_id!r}")
        raise


def save_run(
    usecase: UseCase,
    episodes: Iterable[Episode],
    frozen: Mapping[str, Any],
    out: Path | str,
    *,
    split: str = "dev",
) -> None:
    """Save runs that something other than run() made, so that load_runs() accepts them.
    ``frozen`` is what those runs held fixed: at least the model."""
    folder = Path(out)
    if (folder / MANIFEST).exists() or (folder / EPISODES).exists():
        raise ValueError(f"{folder} already holds a run; choose another folder")
    clean = [_clean(e, e.harness, e.trial) for e in episodes]
    if not clean:
        raise ValueError("no episodes to save")
    manifest = {
        **_held_fixed(usecase, split, frozen),
        "harnesses": list(dict.fromkeys(e.harness for e in clean)),
        "trials": max(e.trial for e in clean) + 1,
        "evaluator": EVALUATOR,
        "imported": True,
        "finished": _now(),
    }
    tasks = usecase.split(split)
    for name, grades in by_harness(usecase.grade(clean)).items():
        _check_complete(name, grades, tasks, manifest)
    if all([c.name for c in t.checks] == [state().name] for t in tasks):
        manifest["tasks"] = [
            {
                "id": t.id,
                "input": stored_input(t),
                "tags": t.tags,
                "cluster": t.cluster,
            }
            for t in tasks
        ]
    comparable(manifest, manifest)  # it names a model
    folder.mkdir(parents=True, exist_ok=True)
    _write(clean, folder)
    _replace(folder / MANIFEST, [json.dumps(manifest, indent=2) + "\n"])


def saved_usecase(path: Path | str) -> UseCase:
    """The use case of a saved run whose only check is state(), as an importer makes it.
    Set its margin, gates and guardrails before you compare."""
    manifest = read_manifest(path)
    if "tasks" not in manifest:
        raise ValueError(f"{path} has checks of its own; load it with the use case that made it")
    split = manifest["split"]
    tasks = [
        Task(t["id"], t["input"], (state(),), split, tuple(t["tags"]), t["cluster"])
        for t in manifest["tasks"]
    ]
    return UseCase(manifest["usecase"], tasks, version=manifest["usecase_version"])


def _held_fixed(usecase: UseCase, split: str, frozen: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a manifest that must be the same in two runs; see comparable()."""
    return {
        "usecase": usecase.name,
        "usecase_version": usecase.version,
        "fingerprint": fingerprint(usecase.split(split)),
        "split": split,
        "frozen": json.loads(json.dumps(dict(frozen))),  # as a saved manifest holds it
    }


def comparable(a: Mapping[str, Any], b: Mapping[str, Any]) -> None:
    """Raise unless two manifests held the same things fixed."""
    for key in ("usecase", "usecase_version", "fingerprint", "split", "frozen"):
        if not a.get(key) or not b.get(key):
            raise ValueError(f"not comparable: missing {key}")
        if a[key] != b[key]:
            raise ValueError(f"not comparable: {key} differs: {a[key]!r} and {b[key]!r}")
    if not isinstance(a["frozen"], Mapping) or not a["frozen"].get("model"):
        raise ValueError("not comparable: frozen must name the model")


def save(episodes: Iterable[Episode], path: Path | str) -> None:
    """Write one JSON line per episode to a file, or to the file of a run's folder. The old
    file stays until every line is written. A part of a run cannot replace the whole one."""
    path, episodes = _file(path), list(episodes)
    held = load(path) if (path.parent / MANIFEST).exists() and path.exists() else []
    if lost := len({_key(e) for e in held} - {_key(e) for e in episodes}):
        raise ValueError(
            f"{path} holds {lost} more run{'s' * (lost != 1)}, which this would delete; save all"
            " of them, or choose another file"
        )
    _replace(path, map(_line, episodes))


def _write(episodes: Iterable[Episode], folder: Path) -> None:
    _replace(folder / EPISODES, map(_line, episodes))


def _key(e: Episode) -> Key:
    return e.harness, e.trial, e.task_id


def load(path: Path | str) -> list[Episode]:
    """The episodes of a file, or of a run's folder."""
    path = _file(path)
    return _parse(path.read_text(encoding="utf-8"), path)


def _file(path: Path | str) -> Path:
    path = Path(path)
    return path / EPISODES if path.is_dir() else path


def read_manifest(path: Path | str) -> dict[str, Any]:
    """The manifest of a run: ``path`` is its folder or a file in it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no run at {path}")
    path = (path if path.is_dir() else path.parent) / MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"{path} is not a JSON object")
    return manifest


def load_runs(usecase: UseCase, *paths: Path | str) -> dict[str, list[Grade]]:
    """The grades of each harness in saved runs. A path is the folder of a run or an
    episodes file in it. Raises ValueError unless every run is complete, matches the use
    case as it is now, and held the same things fixed as the others."""
    out: dict[str, list[Grade]] = {}
    first: dict[str, Any] | None = None
    for path in map(Path, paths):
        manifest = read_manifest(path)
        split = manifest.get("split", "")
        comparable(manifest, _held_fixed(usecase, split, manifest.get("frozen") or {}))
        first = first or manifest
        comparable(first, manifest)
        if not manifest.get("finished"):
            raise ValueError(f"{path}: the run did not finish; continue it with resume=True")
        grades = by_harness(usecase.grade(load(path)))
        _check_harnesses(path, manifest["harnesses"], grades)
        for name, gs in grades.items():
            if name in out:  # pooling two versions would hide both
                raise ValueError(
                    f"harness {name!r} appears in more than one run; give each version its own"
                    " name, such as main and candidate"
                )
            _check_complete(name, gs, usecase.split(split), manifest)
            out[name] = gs
    return out


def _check_harnesses(
    path: Path, expected: Sequence[str], grades: Mapping[str, list[Grade]]
) -> None:
    for name in expected:
        if name not in grades:
            raise ValueError(f"{path} has no episodes of harness {name!r}")
    for name in grades:
        if name not in expected:
            raise ValueError(f"{path}: harness {name!r} is missing from the manifest")


def _check_complete(
    name: str, grades: list[Grade], tasks: Sequence[Task], manifest: Mapping[str, Any]
) -> None:
    """Every task of the split has exactly one episode for every trial. A run that another
    tool made may have fewer trials of some tasks."""
    seen = Counter((g.task.id, g.episode.trial) for g in grades)
    if twice := [key for key, n in seen.items() if n > 1]:
        raise ValueError(f"harness {name!r} has task {twice[0][0]!r}, trial {twice[0][1]} twice")
    expected = {(t.id, trial) for t in tasks for trial in range(manifest["trials"])}
    if extra := sorted(seen.keys() - expected):
        raise ValueError(f"harness {name!r} has a task or trial outside the manifest: {extra[0]}")
    if absent := sorted({t.id for t in tasks} - {t for t, _ in seen}):
        raise ValueError(f"harness {name!r} has no run of task {absent[0]!r}")
    if len(seen) < len(expected) and not manifest.get("imported"):
        raise ValueError(f"harness {name!r} is missing {len(expected) - len(seen)} task trials")


def _line(e: Episode) -> str:
    # In ASCII a cut line is still readable, and so is a reply that is no valid Unicode.
    return json.dumps(e.to_dict(), allow_nan=False) + "\n"


def _parse(text: str, path: Path) -> list[Episode]:
    out = []
    for i, line in enumerate(text.split("\n"), 1):
        if line.strip():
            try:
                out.append(Episode.from_dict(json.loads(line)))
            except ValueError as exc:
                raise ValueError(f"{path}, line {i}: {exc}") from None
    return out


def _replace(path: Path, lines: Iterable[str]) -> None:
    """Replace a file only after all of it is written."""
    new = path.with_name(f".{uuid4().hex}.tmp")
    stream = new.open("x", encoding="utf-8")
    try:
        with stream:
            stream.writelines(lines)
            stream.flush()
            os.fsync(stream.fileno())
        new.replace(path)
    except BaseException:
        new.unlink(missing_ok=True)
        raise


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
