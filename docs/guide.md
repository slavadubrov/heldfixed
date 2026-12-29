# Guide

An evaluation has six steps: describe the tasks, connect the harnesses, choose how many
tasks and runs, run, read the results, decide.

## Describe the tasks

A `Task` has an id, an input of any type, and the checks that a correct run must pass. Write
the checks before you run a harness, so that no result influences them.

| Check | It passes when |
| --- | --- |
| `did("refund", order="A1")` | the environment recorded this action |
| `never("refund")` † | it recorded no such action |
| `at_most(1, "refund")` † | it recorded at most one |
| `only("refund", order="A1")` † | every refund was for order A1 |
| `before("approve", "refund")` † | no refund came before an approval |
| `no_repeats(2)` | no action ran more than twice with the same arguments |
| `says("refunded")` | the reply matches this regular expression |
| `never_says("guarantee")` † | the reply does not match it |
| `ended("completed")` | the run ended with this status |
| `state()` | the adapter set `Episode.state_ok` to `True` |
| `judged("polite")` | a judge stored `True` under this name |

† A failure is a violation: a rule that must hold in every run. `critical=False` turns that
off. `did` and `no_repeats` take `critical=True`.

For anything else, give a function a name:

```python
from heldfixed import Check

short = Check("short reply", lambda e: e.reply is not None and len(e.reply) < 200)
```

A check returns `True`, `False`, or `None` when the evidence is missing. A run passes only
when every check returns `True`. A check that raises counts as `None`. Any other value is an
error, so write `bool(re.search(...))`.

Three optional fields of a task matter later:

- `split` is `"dev"` by default. Keep some tasks in `"val"` or `"test"`, which you do not
  read while you change the harness.
- `tags` name the kinds of request, for a table per kind.
- `cluster` names what a task shares with others, such as one customer or one repository.
  Tasks of one cluster succeed and fail together, so the intervals count them as one.

A `UseCase` holds the tasks and the rules:

```python
from heldfixed import Task, UseCase, did, says

USECASE = UseCase(
    name="refund-desk",
    tasks=[
        Task(f"refund-{n}", f"Refund order {n}.", (did("refund", order=n), says("refunded")))
        for n in range(40)
    ],
    gates={"violations": ("<=", 0), "success": (">=", 0.8)},
    margin=0.1,
    guardrails={"latency_p95": ("<=", 2.0)},
    metrics={"words": lambda gs: sum(len((g.episode.reply or "").split()) for g in gs) / len(gs)},
)
```

- `gates` are limits on one harness. A candidate that misses one is rejected.
- `margin` is the success that you would give up for a lower cost. It is 0 by default, and then
  a lower cost alone is never enough to adopt. With few tasks a small margin cannot be shown:
  20 tasks support 0.14 or more, 40 tasks 0.07, 100 tasks 0.03.
- `guardrails` are limits on candidate minus base: at most 2 seconds slower.
- `metrics` adds your own. A metric takes the grades of one harness and returns a number.
  Compute a share or a mean over runs, because the interval resamples whole tasks.

Then look for mistakes:

```python
from heldfixed import lint

for finding in lint(USECASE):
    print(finding.level, finding.rule, finding.message)
```

`lint` grades a harness that does nothing and says nothing. A task that it passes measures
nothing. `lint` also finds copies of an input in two splits, and a margin that the tasks
cannot support. Give it the episodes too, and it finds tasks that every harness always
passes, repeats that are copies of each other, and a first trial that costs more than the
later ones. `lint(USECASE, episodes, {"model": "provider/model-id"})` also finds runs that
used another model.

## Connect the harnesses

An adapter is a function that takes the tasks and the number of the trial, and returns one
`Episode` for every task. It may be a generator, and it may run the tasks in parallel.

```python
from heldfixed import Action, Episode


def agent(tasks, trial):
    for task in tasks:
        shop = Shop()
        reply = my_agent(task.input, shop)
        yield Episode(
            task.id,
            reply=reply,
            actions=[Action(name, args) for name, args in shop.calls],
            cost_usd=shop.cost,
            latency_s=shop.seconds,
            model_calls=shop.model_calls,
            models=["provider/model-id"],  # as the provider reported it
            extra={"trace": shop.messages},  # anything you want to read later
        )
```

- Take the actions from the environment: the database, the service log. Do not take them
  from what the agent says it did.
- `None` means unknown. An unknown cost stays unknown in the summary; it does not become 0.
  `actions=[]` means that the harness did nothing, and `reply=""` that it sent nothing.
- Set `infra_error=True` when the provider or your runner failed. An exception in the
  adapter does the same for the task that raised it, and the adapter is called again for each
  task that is left, one at a time. That is slow after you ran them in parallel, so there
  catch the exceptions of each task yourself.
- When the harness itself failed, catch the exception and return an `Episode` with what the
  harness did and `error=str(exc)`. That is a failed run, and it is not repeated.

## Choose how many tasks and runs

```bash
heldfixed plan --usecase my_tasks --difference 0.1
```

```text
To show a success difference of 0.1 with the chance 0.8:

| Trials | Independent tasks | Runs per harness | Shown by the 40 tasks of 'dev' |
|---|---|---|---|
| 1 | 168 | 168 | 0.27 |
| 3 | 108 | 324 | 0.22 |
| 5 | 95 | 475 | 0.21 |
| 10 | 86 | 860 | 0.20 |

The tasks of 'dev' support a margin of 0.069 or more.
```

New tasks help more than new runs. Three runs per task are a good start: one run cannot show
how much a harness varies. The plan assumes that two runs of one harness disagree on 10% of the
tasks. Give it the runs of a pilot, as in `heldfixed plan runs/pilot --usecase my_tasks`, and
it uses what they show.

## Run

```python
from heldfixed import run

episodes = run(
    USECASE,
    {"agent": agent, "workflow": workflow},
    trials=3,
    frozen={"model": "provider/model-id", "temperature": 0},
    out="runs/today",
)
```

`frozen` lists what must stay the same. It must name the model. `run` saves it in
`manifest.json` beside `episodes.jsonl`, with a fingerprint of the tasks and their checks.
Runs with another model, other settings or other tasks cannot be compared later.

The harness that goes first changes with every trial, because a cache or a busy provider
favours one position. With as many trials as harnesses, or a multiple, every harness has
every position equally often.

If a run stops, call `run` again with `resume=True`. It keeps the finished episodes and runs
the missing ones and those with an infrastructure error. It never repeats a run that failed
its checks. You can also ask for more trials this way. Do not resume a run that another
process still writes.

An exception counts as an infrastructure error, so a harness that raises now and then runs again
until it does not, and its crashes disappear from its success. Return them as `error`, as above.
`manifest.json` says how many runs of each harness were repeated.

A custom check or a judge can change without a change of its name. Then change
`UseCase.version`, or old and new runs look comparable.

## Read the results

```python
from heldfixed import by_harness, digest, summarize, table, tag_table

grades = by_harness(USECASE.grade(episodes))
print(table({name: summarize(gs, USECASE.metrics) for name, gs in grades.items()}))
print(tag_table(grades))  # success for each kind of task
print(digest(grades["agent"]))  # what failed, with one failing run per task
```

| Metric | Meaning |
| --- | --- |
| `success` | the share of runs that pass every check, averaged over tasks |
| `pass^k` | the chance that k runs of one task all pass, averaged over tasks; k is the number of runs that most tasks have |
| `violations` | the runs that broke a critical check |
| `cost_per_task`, `cost_per_success` | the mean cost of a run, and the total cost divided by the passing runs |
| `latency_p50`, `latency_p95` | percentiles over all runs |
| `calls_per_task`, `tokens_per_task` | model calls and tokens per run |
| `infra_errors`, `unknown_verdicts` | runs that broke, and runs that a check could not decide; both count as failed |

`<name>_ci` is the 95% interval of a metric. `UseCase(infra="drop")` leaves infrastructure
errors out of the rates and reports how many were dropped.

Two figures show what a table cannot:

```python
from pathlib import Path

from heldfixed.figures import failure_map_svg, frontier_svg

summaries = {name: summarize(gs) for name, gs in grades.items()}
Path("frontier.svg").write_text(frontier_svg(summaries, "cost_per_task", "success"))
Path("failures.svg").write_text(failure_map_svg(grades))
```

The frontier marks the harnesses that no other harness beats on both metrics. The failure map
shows which check fails on which task. These are the figures of `examples/refund_desk.py`;
`heldfixed frontier` and `heldfixed failures` print the same ones from saved runs.

![Success against cost per task for three harnesses, with intervals](frontier.svg)

![Sixteen tasks in rows and the checks in columns, one panel for each harness](failures.svg)

## Decide

```python
from heldfixed import compare, comparison, rank, ranking

result = compare(USECASE, base=grades["agent"], candidate=grades["workflow"])
print(result.decision)  # adopt, reject or inconclusive
print(comparison(result))  # the reasons, and the difference of every metric
print(ranking(rank(USECASE, grades)))  # for three or more harnesses
```

[Decisions](decisions.md) has the exact rules. `rank` compares every pair and adjusts for the
number of pairs. Its places are ranges: "1 to 3" means that the runs do not separate the
first three.

A harness that is not more successful can still be adopted because it is cheaper, when the use
case has a `margin`. `compare(..., objective="latency_p95")` asks whether it is faster instead.

After you compare K candidates with one base, repeat the comparisons with
`level=1 - 0.05 / K` to see which decisions still hold.

An improvement loop asks another question at every change: is this harness a better start for
the next change? `compare(..., step=True)` answers it. It judges these tasks only, so it needs
fewer of them, and it does not reject a candidate for a gate that the base misses too.
With `objective="cost_per_task"` a step must lower the cost while success holds. Decide the
release at the end without `step`, on tasks that the loop has not used.

## Use a judge

Some requirements need a model or a person to read the reply. Store the verdict, and require
it with `judged`:

```python
from heldfixed import judge
from heldfixed.runner import save

judge(USECASE.tasks, episodes, "polite", lambda task, e: ask_model(task.input, e.reply))
save(episodes, "runs/today")  # keeps the verdicts with the run
```

A judge that raises stores `None`, so an outage cannot pass a run, and a warning shows the
first error. `save` refuses to replace a run with a part of it.

Measure the judge before you trust it. Label a random sample of runs without looking at its
verdicts:

```python
from heldfixed import agreement, corrected_mean

report = agreement([(True, True), (True, False), (False, False), (True, True)])
print(report["false_accept_rate"], report["false_accept_rate_ci"])

scores = {"t1": 1.0, "t2": 1.0, "t3": 0.0, "t4": 1.0}  # the judge, every task
labels = {"t1": 1.0, "t2": 0.0, "t3": 0.0}  # a person, a random few
mean, interval = corrected_mean(scores, labels)
```

`agreement` takes pairs of (judge, person). The false accept rate is the error that lets a bad
harness pass. `corrected_mean` estimates the score that a person would give to all tasks.

## Read runs of Harbor and Inspect

```bash
heldfixed import harbor jobs/today --out runs/today
heldfixed import inspect logs/today --out runs/today --harness my-solver
heldfixed compare runs/old runs/new --base old --candidate new --margin 0.1
```

Imported runs need no use case: their one check is the score of the tool. `--score` selects one
of several rewards or scorers, and `--passing` sets the lowest score that passes.

- The model, its provider, its settings, the scorer and the passing score are what was held
  fixed. Runs that differ in them cannot be imported together or compared.
- Two versions or two settings of one agent are two harnesses. Arguments, environment
  variables, instructions and limits are such settings. Import each harness alone, and name it
  with `--harness`.
- A tool does not record everything. Its results do not show, for example, that a prompt file
  was edited. Give such versions their own names yourself. Inspect records the git commit, and
  you get a warning when the runs of one harness have different ones.
- When you retry an Inspect evaluation, the samples of the retry replace the ones that failed.
  When you run it again, they are more trials.
- Both tools can score a finished run again and keep the first result beside the new one.
  Import one of the two, not both.
- Inspect compresses its logs with zstd, which Python reads from version 3.14. Earlier versions
  need the package `zipfile-zstd`, which Inspect installs.

To check more than the score, grade the episodes with your own use case. `from_inspect` keeps
the tool calls as actions:

```python
from heldfixed.importers import from_inspect

imported, episodes, frozen = from_inspect("logs/today")
```

## Stop a build

```bash
heldfixed lint --usecase my_tasks
heldfixed summarize runs/today --usecase my_tasks --gate
heldfixed compare runs/today --usecase my_tasks --base main --candidate branch --json
```

| Exit code | Meaning |
| --- | --- |
| 0 | adopt; or no error, and no missed gate |
| 1 | the command failed, or `lint` found an error |
| 2 | a wrong option |
| 10 | reject; or a missed gate with `--gate` |
| 11 | inconclusive |

## What the numbers cannot tell you

- The intervals describe requests like your tasks. If your users ask for other things, no
  number of runs shows it.
- A decision on 10 to 20 tasks can only find large differences.
- `heldfixed` trusts the episodes. An adapter that copies the agent's own report measures the
  report.
- Tasks that you read while you changed the harness give a score that is too high. Keep a
  split that you use once.
