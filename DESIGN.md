# Design

## What it does, and what it does not

`heldfixed` answers one question: may this harness replace that one, when the model stays the
same? It checks the tasks, runs the harnesses in a fair order, grades what they did, and
decides.

It leaves four things to other tools:

- **Running agents in sandboxes.** [Harbor](https://harborframework.com) and
  [Inspect](https://inspect.aisi.org.uk) do that, and `heldfixed` reads their results.
- **Ready-made scores for text**, such as faithfulness or tone. Write a check, or bring a judge.
- **Ranking by votes**, as in chat arenas. When people or judges compare pairs of answers, use a
  Bradley-Terry library such as [Evalica](https://github.com/dustalov/evalica). Here every run has
  its own result, so the difference can be measured directly.
- **Storage and dashboards.** A run is a folder with two text files.

## The parts

Each row uses only the rows above it, and modules of its own row.

| Module | Content |
| --- | --- |
| `core` | `Task`, `Check`, `Episode`, `Grade`, the built-in checks |
| `stats` | intervals and tests on plain numbers |
| `metrics` | the metrics of one harness, with intervals over tasks |
| `usecase` | `UseCase`: the tasks and the rules |
| `runner` | `run`, resume, saved runs, the manifest |
| `decisions` | `compare` and `rank` |
| `plan`, `findings`, `judges`, `importers` | the size of an evaluation, `lint`, judges, other tools |
| `report`, `figures`, `cli` | Markdown, SVG and the command |

## Choices

**Functions in place of base classes.** A harness is a function from tasks to episodes. A check is
a function with a name. A metric is a function from grades to a number. There is nothing to inherit
from and nothing to register. The dataclasses hold data and few methods.

**Unknown is a value.** A check returns `True`, `False` or `None`, and a missing cost is `None`.
`None` never passes and never counts as zero.

**Actions come from the environment.** `Episode.actions` holds what the environment recorded. A
check on the agent's own report would grade the report.

**A saved run records what was held fixed.** The manifest stores the model, the settings, and a
fingerprint of the tasks with the names of their checks. A built-in check has its arguments in its
name. Runs whose manifests differ cannot be compared.

**No dependencies.** `heldfixed` is installed beside the agent that it tests, so each dependency
could conflict with one of the agent's. The two candidates were Pydantic and SciPy.
Data enters in one place, `Episode.from_dict`, which checks it. The statistics need 220 lines. They
were compared with SciPy, statsmodels and NumPy, and differ by less than 3e-12.

**Student's t before the bootstrap.** Most metrics are averages over tasks. For those the t interval
is as accurate, needs no random numbers, and is not too narrow for 10 tasks.

**Few outcomes.** A comparison ends in one of three words. "Inconclusive" is separate from "reject",
because the two ask for different work: more tasks, or another harness.

## Sources

- Miller, Adding Error Bars to Evals, [arXiv 2411.00640](https://arxiv.org/abs/2411.00640): the
  task as the unit, clusters, the number of tasks
- Agresti and Coull, The American Statistician 52(2), 1998: imaginary observations for a rate
- Hesterberg, The American Statistician 69(4), 2015: the expanded percentile bootstrap
- Fisher, The Design of Experiments, 1935: the sign-flip test and the exact test
- Holm, Scandinavian Journal of Statistics 6(2), 1979: several comparisons at once
- Wilson, Journal of the American Statistical Association 22, 1927: the interval of a judge's error
  rate
- Angelopoulos, Duchi and Zrnic, PPI++, [arXiv 2311.01453](https://arxiv.org/abs/2311.01453): a
  judge corrected by labels

## Compatibility

Until version 1.0 a minor version may change the interface, and the changelog says how. A patch
version does not. Runs that `harness-evals` 0.9 saved can be read; for `never_says` see the
changelog.
