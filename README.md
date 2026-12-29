# heldfixed

Decide whether a new version of an LLM agent should replace the old one.

A harness is the code around a model: its prompts, tools and control flow. `heldfixed` runs two
or more harnesses on the same tasks with the same model, checks what each run did, and answers
adopt, reject or inconclusive, with the reasons. It is for engineers who change an agent often and
want to know whether a change helps. The article
[Evaluating an agent harness with the model held fixed](https://slavadubrov.com/blog/2026/11/16/evaluating-agent-harnesses/)
explains the method.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/slavadubrov/heldfixed/main/docs/diagrams/refund-desk.dark.svg">
  <img alt="Three harnesses run the same 16 customer messages six times each. The agent passes 89 of 96 runs and breaks the refund policy in 5, so heldfixed adopts guarded, which passes all 96. The workflow costs 72% less and passes 78 of 96; the answer is inconclusive, because 16 tasks cannot rule out a success loss of 0.42 and the limit is 0.2." src="https://raw.githubusercontent.com/slavadubrov/heldfixed/main/docs/diagrams/refund-desk.svg" width="840">
</picture>

- Every metric comes with a 95% interval over tasks.
- Cost, latency, repeatability and broken rules are reported beside success, and each of them can
  block an adoption.
- `lint` finds mistakes in the evaluation itself, such as a task that a harness passes by doing
  nothing. `plan` says how many tasks a difference needs.
- It never calls a model. Your code runs the harness, or [Harbor](https://harborframework.com) or
  [Inspect](https://inspect.aisi.org.uk) does, and `heldfixed` reads their results.

## Install

```bash
pip install heldfixed    # or: uv add heldfixed
```

It needs Python 3.12 or later and installs nothing else.

## Run the example

The figure shows `examples/refund_desk.py`. Its model is simulated, so it needs no API key and takes
one second. You need [uv](https://docs.astral.sh/uv/) and Make:

```bash
git clone https://github.com/slavadubrov/heldfixed
cd heldfixed
make example
```

It prints the metrics of the three harnesses and both decisions. This is the second one:

```text
**workflow** against **guarded** on 16 tasks: **inconclusive**

- cheaper per task (-0.00017 to -0.00014), but 16 tasks cannot rule out a success loss of
  0.423; the margin is 0.2; keep the base
```

## Evaluate your own harness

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

Connect each harness with a function that returns one `Episode` for every task. An episode records
one run: the reply, the actions that your test environment saw, and the cost.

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

Run every task three times with each harness, then compare:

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

## How it decides

Success is the share of runs that pass every check, averaged over tasks. You set three kinds of
limits in `UseCase`:

- A gate is a limit for one harness, such as no broken rule or a success of at least 0.8.
- A guardrail is a limit for the change of a metric, such as at most 2 seconds slower.
- The margin is the success that you would give up for a lower cost. The default is 0, and then a
  lower cost alone is never enough.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/slavadubrov/heldfixed/main/docs/diagrams/which-rule-decides.dark.svg">
  <img alt="Eight rules in a fixed order; the first one that applies decides. Four comparisons of the example stop at rule 1 (reject, 5 broken rules), rule 4 (reject, 5.6 to 6.6 seconds slower), rule 5 (adopt, broken rules fall from 5 to 0) and rule 8 (inconclusive, a success loss of 0.42 is possible)." src="https://raw.githubusercontent.com/slavadubrov/heldfixed/main/docs/diagrams/which-rule-decides.svg" width="840">
</picture>

The task is the unit of evidence, not the run: ten runs of one task say little about the next task.
In simulations of two equal harnesses, at most about 2% of comparisons adopt the candidate for its
success. With a margin, up to 2.5% more adopt it because it looks cheaper.
[Decisions](https://github.com/slavadubrov/heldfixed/blob/main/docs/decisions.md) has the exact
rules, the simulations and the statistics.

## Command line

The commands read saved runs. `my_tasks` is the Python module that holds `USECASE`.

```bash
heldfixed lint --usecase my_tasks                        # mistakes in the tasks
heldfixed plan --usecase my_tasks --difference 0.1       # how many tasks you need
heldfixed summarize runs/today --usecase my_tasks        # every metric, per harness
heldfixed compare runs/today --usecase my_tasks --base agent --candidate workflow
heldfixed rank runs/today --usecase my_tasks             # several harnesses at once
heldfixed digest runs/today --usecase my_tasks           # what failed, with an example
heldfixed frontier runs/today --usecase my_tasks         # prints an SVG: success against cost
heldfixed failures runs/today --usecase my_tasks         # prints an SVG: the failed checks
heldfixed import harbor jobs/today --out runs/today      # or: import inspect logs/today
```

`compare` exits with 0 for adopt, 10 for reject and 11 for inconclusive, so a build can act on it.
`--json` prints the result as data. `--usecase` runs the module that you name, so name only modules
that you trust.

## Limits

- The intervals describe requests like your tasks. If your users ask for other things, no number of
  runs shows it.
- 10 to 20 tasks can only show large differences. To find a difference of 0.2, `plan` asks for 46
  tasks with 3 runs each.
- `heldfixed` trusts the episodes. Take the actions from your database or service log, not from what
  the agent says it did.

## Documentation

- [Guide](https://github.com/slavadubrov/heldfixed/blob/main/docs/guide.md): tasks, adapters, runs,
  metrics, judges and imports
- [Design](https://github.com/slavadubrov/heldfixed/blob/main/DESIGN.md): what the library does not
  do, and why
- [Changelog](https://github.com/slavadubrov/heldfixed/blob/main/CHANGELOG.md): it continues
  `harness-evals`, with a list of what changed
- [Contributing](https://github.com/slavadubrov/heldfixed/blob/main/CONTRIBUTING.md): the setup and
  `make check`

[heldfixed-loop](https://github.com/slavadubrov/heldfixed-loop) uses these rules in a loop: a coding
agent changes the harness, and `heldfixed` decides which changes stay. The article
[Closing the loop](https://slavadubrov.com/blog/2026/11/26/closing-the-loop-agent-harness/) describes it.

MIT licence.
