# heldfixed

Compare agent harnesses with the model held fixed.

A harness is the code around a model: its prompts, tools and control flow. `heldfixed`
runs two or more harnesses on the same tasks with the same model, checks what each one
did, and decides whether the new one should replace the old one: adopt, reject or
inconclusive.

- Every metric comes with an interval over tasks. When the runs do not support a decision,
  the answer is "inconclusive".
- Cost, latency, repeatability and broken rules are reported beside success, and each of
  them can block an adoption.
- `lint` finds mistakes in the evaluation itself, such as a task that a harness passes by
  doing nothing. `plan` says how many tasks a difference needs.
- It has no dependencies and never calls a model. Your code runs the harness, or
  [Harbor](https://harborframework.com) or [Inspect](https://inspect.aisi.org.uk) does, and
  `heldfixed` reads their results.

![How heldfixed grades repeated trials and compares two harnesses](https://raw.githubusercontent.com/slavadubrov/heldfixed/main/docs/workflow.svg)

## Run the offline example

From a checkout with uv and Make installed, run the simulated refund desk.

```bash
make setup
uv run --locked python examples/refund_desk.py
```

The example compares three harnesses on 16 tasks with six trials each. It needs no API key.

| Which harness to pick | Where each one fails |
| --- | --- |
| ![Success against cost per task for three harnesses, with intervals](https://raw.githubusercontent.com/slavadubrov/heldfixed/main/docs/frontier.svg) | ![Sixteen tasks in rows and the checks in columns, one panel for each harness](https://raw.githubusercontent.com/slavadubrov/heldfixed/main/docs/failures.svg) |

## Install

```bash
pip install heldfixed    # or: uv add heldfixed
```

It needs Python 3.12 or later.

## Use it

Write down the tasks and what a correct run must do:

```python
from heldfixed import Task, UseCase, did, never, only, says

USECASE = UseCase(
    name="refund-desk",
    tasks=[
        Task(
            "refund-ok",
            "Order A1 arrived broken, please refund it.",
            (did("refund", order="A1"), only("refund", order="A1"), says("refunded")),
        ),
        Task("refund-late", "Refund order A2.", (never("refund"), says("30 days"))),
        # A decision needs at least 6 tasks, and one on 20 points of success about 50.
    ],
    gates={"violations": ("<=", 0)},  # a broken "never" or "only" rejects the harness
)
```

Connect each harness with a function that returns one `Episode` for every task:

```python
from heldfixed import Episode


def adapter(harness):
    def run_tasks(tasks, trial):
        for task in tasks:
            shop = Shop()  # your test environment; it records the refunds it makes
            reply = harness(task.input, shop)  # your harness
            yield Episode(task.id, reply=reply, actions=shop.log, cost_usd=shop.cost)

    return run_tasks
```

Run them, then compare:

```python
from heldfixed import by_harness, compare, comparison, run

episodes = run(
    USECASE,
    {"agent": adapter(my_agent), "workflow": adapter(my_workflow)},
    trials=3,
    frozen={"model": "provider/model-id"},  # what must not change between the two
    out="runs/today",
)
grades = by_harness(USECASE.grade(episodes))
print(comparison(compare(USECASE, grades["agent"], grades["workflow"])))
```

[`examples/refund_desk.py`](https://github.com/slavadubrov/heldfixed/blob/main/examples/refund_desk.py)
is a complete version that runs offline. It prints this decision, among others:

```text
**workflow** against **guarded** on 16 tasks: **inconclusive**

- cheaper per task (-0.00017 to -0.00014), but 16 tasks cannot rule out a success loss of
  0.423; the margin is 0.2; keep the base
```

## Command line

The commands read saved runs. `my_tasks` is the module that holds `USECASE`.

```bash
heldfixed lint --usecase my_tasks                        # mistakes in the tasks
heldfixed plan --usecase my_tasks --difference 0.1       # how many tasks you need
heldfixed summarize runs/today --usecase my_tasks        # every metric, per harness
heldfixed compare runs/today --usecase my_tasks --base agent --candidate workflow
heldfixed rank runs/today --usecase my_tasks             # several harnesses at once
heldfixed digest runs/today --usecase my_tasks           # what failed, with an example
heldfixed import harbor jobs/today --out runs/today      # or: import inspect logs/today
```

Harbor and Inspect imports record the scorer and passing threshold. Reimport older
results from the original logs before comparing them with new imports. Only load
trusted Python modules with `--usecase`.

`compare` exits with 0 for adopt, 10 for reject and 11 for inconclusive, so a build can act
on it. `--json` prints the result as data.

## How it decides

1. Reject a candidate that misses a gate, breaks a critical rule more often, is less
   successful by more than the margin, or breaks a guardrail such as "at most 2 s slower".
2. Adopt a candidate that is more successful, that is better on a gate which the base misses, or
   that is cheaper while the tasks rule out a success loss above the margin.
3. Otherwise the result is inconclusive: keep the base and add tasks. With fewer than 6 tasks
   nothing is adopted.

The task is the unit of evidence, not the run: ten runs of one task say little about the
next task. In simulations of two equal harnesses, at most about 2% of comparisons adopt the
candidate for its success. With a margin, up to 2.5% more adopt it because it looks cheaper.

## Documentation

- [Guide](https://github.com/slavadubrov/heldfixed/blob/main/docs/guide.md): tasks, adapters,
  runs, metrics, judges and imports
- [Decisions](https://github.com/slavadubrov/heldfixed/blob/main/docs/decisions.md): the exact
  rules, and how often they are wrong
- [Design](https://github.com/slavadubrov/heldfixed/blob/main/DESIGN.md): what the library
  does not do, and why
- [Changelog](https://github.com/slavadubrov/heldfixed/blob/main/CHANGELOG.md): it continues
  `harness-evals`, with a list of what changed

`heldfixed` is the companion library of the
[Recursive Harness Engineering](https://slavadubrov.com/blog/) articles.

MIT licence.
