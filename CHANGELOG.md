# Changelog

## 0.10.1 (2026-12-28)

### Saved runs

- Compare imported results only when the scorers and passing thresholds match. Version 0.10.0 did
  not check this: with a lower `--passing` for the candidate, or another reward, `compare` could
  adopt a harness that is no better. Results that were imported with 0.10.0 must be imported again
  before you compare them with new imports.
- Reject invalid episode fields and harness names absent from the manifest.
- Use unique temporary files so saving a run leaves existing `.tmp` files alone.

## 0.10.0 (2026-12-28)

The first release as `heldfixed`. The library was called `harness-evals` until version 0.9.1. That
name on PyPI belongs to another project.

### New

- `lint` finds mistakes in tasks and in runs.
- `plan` says how many tasks a difference needs, and what the tasks you have can show.
- `rank` orders several harnesses and gives each one the range of places that the runs allow.
- `run(..., resume=True)` continues a run that stopped, or adds trials to it.
- An adapter that raises loses one task, and no longer every task of the batch.
- `Task.cluster` marks tasks that are not independent, and every interval respects it.
- `Task.tags` with `tag_table` and `summarize --by-tag` show success for each kind of task.
- New checks on the order and the repetition of actions: `only`, `before`, `no_repeats`.
- `heldfixed import` and `heldfixed.importers` read Harbor jobs and Inspect logs.
- `corrected_mean` corrects a judge with a person's labels. `agreement` has intervals.
- `UseCase(infra="drop")` leaves infrastructure errors out of the rates.
- `compare(..., objective="latency_p95")` also works without `step=True`: it adopts a faster harness
  that is no less successful.
- Exit codes and `--json` for builds.

### Changed decisions

- **More runs no longer lower the chance to adopt a real gain.** The rule for higher success used
  the Wilcoxon signed-rank test, which ranks the differences. With more runs per task, more tasks
  differ a little by chance, and the test ranks them too. In a simulation with 100 tasks, where one
  task in ten goes from never to always passing, the old rule adopted 81% of the candidates with 3
  runs per task and 64% with 10. The new rule uses a sign-flip test of the mean. It adopts 81% and
  94%.
- **"Cheaper and no worse" needs enough tasks.** The old rule accepted a candidate when the observed
  loss was small. The new one asks what loss the tasks can rule out: 20 tasks support a margin of
  0.14 or more, 100 tasks 0.03.
- **A base below its bar is no longer enough.** The old rule replaced a base that missed a gate with
  any candidate that met all of them, even on 3 tasks, and even when the runs showed a loss of
  success. Now it takes 6 independent tasks, a better value of the gate's metric that is not chance,
  and no loss of success or broken guardrail that the intervals establish.
- **Runs that the provider broke no longer decide.** They still count as failed. When a harness is
  adopted or rejected only because of them, the result is inconclusive.
- **Intervals are wider with few tasks.** A mean over tasks has Student's t interval in place of a
  bootstrap. The interval of a success rate is never 1 to 1.
- **Violations are compared as shares of the runs**, because two harnesses can have different numbers
  of runs.

### Moving from harness-evals 0.9

Replace the import `harness_evals` with `heldfixed`, and the command `harness-evals` with
`heldfixed`. Saved runs can be read, with one exception: `never_says` in the table.

| harness-evals 0.9 | heldfixed 0.10 |
| --- | --- |
| `Episode()` has `actions=[]` | `actions=None`, which means "not recorded"; pass `[]` when the harness did nothing |
| `reply=None` counts as an empty reply | it means "not recorded", and a check of the reply stays undecided; pass `""` when nothing was sent |
| a check or a judge that returns `1` or a match is undecided | it is an error; return `True`, `False` or `None` |
| a failed `never_says` is not a violation | it is one; `never_says(..., critical=False)` keeps the old meaning, and old runs need it |
| `UseCase("desk", tasks, gates)` | `UseCase("desk", tasks, gates=gates)`; the rules are keywords |
| `table(summaries, extra=[...])` | `table(summaries)`; your own metrics appear by themselves |
| `digest(USECASE, grades)`, `failure_map_svg(USECASE, grades)` | the same without the use case |
| `frontier_svg`, `failure_map_svg` at the top level | in `heldfixed.figures` |
| `failures`, `pareto`, `pass_hat_k`, `pass_at_k` at the top level | in `heldfixed.metrics` |
| `fingerprint`, `comparable`, `load`, `save` at the top level | in `heldfixed.runner` |
| `gate_failures`, `grade` at the top level | in `heldfixed.decisions`, `heldfixed.core` |
| `agreement(...)["confusion"]["True as False"]` | `["judge True, person False"]` |
| `decide`, `sign_test`, `wilcoxon_test`, `run_permutation_test` | removed; `compare` decides |
| the command takes `runs/today/episodes.jsonl` | it takes the folder `runs/today`; the file works too |
| the command needs no manifest for `summarize` | every command needs the manifest |
| `compare` exits with 0 for every decision | 0 adopt, 10 reject, 11 inconclusive |
