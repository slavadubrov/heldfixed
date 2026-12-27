# How heldfixed decides

`compare(usecase, base, candidate)` pairs the two harnesses task by task. For every metric it
takes candidate minus base on each task, averages the differences, and computes a 95%
interval of the average. Then it applies these rules in order. The first one that fits
decides.

| | Rule | Decision |
| --- | --- | --- |
| 1 | The candidate misses a gate. | reject |
| 2 | A larger share of the candidate's runs has a violation. | reject |
| 3 | There are fewer than 6 independent tasks. | inconclusive |
| 4 | The whole interval of the success difference lies below minus the margin, or the whole interval of a guardrail lies past its limit. | reject |
| 5 | The base misses a gate, and the candidate is better on that metric by more than chance †. | adopt |
| 6 | The whole interval of the success difference lies above 0, and a sign-flip test gives p ≤ 0.05. | adopt * |
| 7 | The whole interval of the cost difference lies below 0, and the tasks rule out a success loss above the margin. | adopt * |
| 8 | None of the above. | inconclusive |

\* Inconclusive when the interval of a guardrail crosses its limit or cannot be computed. Rule 5
adopts in that case too. Its reasons name the guardrail, and a success that may be lower.

† For `success`, `pass^k` and `violations`, a one-sided permutation test of the runs gives
p ≤ 0.05, as in a step below. For another metric, its whole interval lies on the better side of
zero. The counts `infra_errors`, `unknown_verdicts` and `unknown_cost` describe the evaluation and
not the harness, so rule 5 ignores them.

- Rules 1 and 2 read measured values, not intervals. A gate is your own requirement, so leave
  room for noise when you set it.
- A candidate misses a gate on a metric that was not measured. It misses a cost gate while the
  cost of any of its runs is unknown. For the base an unknown metric shows nothing, so rule 5
  needs a measured value.
- Rule 7 needs a `margin` above 0. With the default of 0 a lower cost alone is never enough.
- `objective="latency_p95"` puts that metric in the place of the cost in rule 7. `latency_p50`,
  `calls_per_task` and `tokens_per_task` work too.
- A run that the provider or the runner broke counts as failed, or is left out with
  `infra="drop"`. When a harness is adopted or rejected only because broken runs count as failed,
  the result is inconclusive. If the provider broke them, run them again with `resume=True`.
- Inconclusive means: keep the base. The reasons say what was missing.

`level` replaces 95% and 0.05 in every rule: `level=0.99` uses 99% intervals and p ≤ 0.01. The
intervals of one harness, as `summarize` gives them, stay at 95%.

## One step of an improvement loop

`compare(..., step=True)` asks whether the candidate is a better start for the next change.
Rules 1 to 4 stay, with two changes: a gate that the base misses too does not reject the
candidate, and the interval of the success difference does not decide. Rule 5 is off. The runs
of these tasks then decide:

- Reject if the change broke a task. A task is broken when the candidate passes it less often
  and a one-sided Fisher exact test on its runs gives p ≤ 0.05. With 3 runs each, only a fall
  from 3 passed runs to 0 is enough.
- Adopt if the candidate passes more runs, and a one-sided permutation test gives p ≤ 0.05. It
  counts how often swapping the two harnesses at random within each task gives as many passes.

With `objective="cost_per_task"`, or another metric of rule 7, a step is adopted when the whole
interval of that metric lies below 0 and success holds. Success holds when its interval does not
reach below minus the margin, or when no task is worse. In this mode a success interval that lies
below minus the margin rejects the step, as in rule 4.

A step says nothing about new tasks. Decide the release with the normal rule.

## Ranking

`rank` tests every pair of harnesses on the tasks both ran, and adjusts the p-values for the
number of pairs (Holm, 1979). The best place of a harness is one plus the number of harnesses
that beat it. Its worst place is the number of harnesses minus the number that it beats.

## Why these methods

**The task is the unit.** Ten runs of one task say little about another task. Every interval is
therefore Student's t over the averages of the tasks. Tasks with the same `cluster` are added up
first, and the standard error is computed over the clusters.

**Two imaginary tasks for one success rate.** If 32 of 32 tasks pass, the plain interval is 1 to
1, as if no task could ever fail. The interval of a rate therefore adds one task that always
passes and one that always fails. The table "One success rate" below shows the effect.

**Two conditions for a gain.** When 4 of 40 tasks change and all 4 improve, a t interval can lie
above 0. But 4 changes go in the same direction by chance in 1 of 8 cases. The sign-flip test
measures that: it counts how often random signs on the differences give a sum at least as far from
0. When no task gets worse, at least 6 must improve.

**A stricter test for "no worse".** Rule 7 makes a claim about a loss that the tasks did not show.
Its interval adds one imaginary task that is lost and one that is gained. This is why a small
margin needs many tasks: two harnesses that pass exactly the same 20 tasks still leave room for a
loss of 0.14.

**A bootstrap for the rest.** Percentiles, cost per success and your own metrics have no simple
formula. They get a bootstrap interval over whole tasks, widened for small numbers of tasks as
Hesterberg (2015) describes.

**A judge corrected by labels.** `corrected_mean` follows prediction-powered inference (PPI++,
Angelopoulos, Duchi and Zrnic, 2023). With 40 labels or fewer the published interval is too narrow:
at a true rate of 0.95 and 20 labels it holds the truth in 62% of simulations. This one uses
Student's t and adds two imaginary labels on which the judge is wrong.

## How often it is wrong

[`simulate.py`](simulate.py) invents harnesses with known pass rates, and counts the decisions.
`uv run python docs/simulate.py` repeats it in about 20 seconds.

### Two equal harnesses: how often a release adopts the candidate

By chance a 95% interval lies above 0 in 2.5% of comparisons. The sign-flip test lowers that
when few tasks change. These harnesses cost the same. When the costs vary and the margin is above
0, one of two equal harnesses can look cheaper by chance, and rule 7 adds up to 2.5%.

| Tasks | 1 run | 3 runs | 5 runs | 10 runs |
|---|---|---|---|---|
| 8 | 0.0% | 0.0% | 0.0% | 0.1% |
| 16 | 0.0% | 0.1% | 0.2% | 1.1% |
| 32 | 0.1% | 0.6% | 1.1% | 1.1% |
| 100 | 0.9% | 1.3% | 1.5% | 2.1% |

### Two equal harnesses near a gate: how often a release adopts the candidate

Each task has 3 runs. The third column is how often the base misses the gate and the candidate
clears it, by chance. Rule 5 therefore asks for a test of the runs. A gate on another metric, such as
a cost, adds at most about 2.5% to the table above.

| Gate | Tasks | Only the base misses the gate | Adopted |
|---|---|---|---|
| no violations; 0.5% of all runs have one | 8 | 10% | 0.0% |
| no violations; 0.5% of all runs have one | 16 | 18% | 0.2% |
| no violations; 0.5% of all runs have one | 32 | 22% | 0.9% |
| no violations; 0.5% of all runs have one | 100 | 18% | 1.1% |
| success of at least the true rate | 8 | 6% | 0.2% |
| success of at least the true rate | 16 | 7% | 1.1% |
| success of at least the true rate | 32 | 7% | 1.3% |
| success of at least the true rate | 100 | 8% | 2.3% |

### A real gain: how often it is adopted, with the tasks that plan asks for

The tasks that gain go from never passing to always passing. `plan` aims at 80%. It assumes that
two runs of one harness disagree on 10% of the tasks; here they disagree on 12%.

| Gain | 1 run | 3 runs | 5 runs | 10 runs |
|---|---|---|---|---|
| 0.1 | 78% (168 tasks) | 82% (108 tasks) | 86% (95 tasks) | 89% (86 tasks) |
| 0.15 | 80% (92 tasks) | 87% (65 tasks) | 88% (59 tasks) | 91% (55 tasks) |
| 0.2 | 80% (61 tasks) | 86% (46 tasks) | 91% (43 tasks) | 92% (40 tasks) |

### A loss as large as the margin: how often it passes as no worse

A 95% interval should let 2.5% pass. 0.0% means that so few tasks can never support this margin.

| Margin | Tasks | Smallest margin they support | heldfixed | Plain t interval |
|---|---|---|---|---|
| 0.05 | 32 | 0.086 | 0.0% | 19.2% |
| 0.05 | 50 | 0.055 | 0.0% | 8.2% |
| 0.05 | 100 | 0.028 | 4.1% | 12.2% |
| 0.05 | 200 | 0.014 | 2.7% | 6.4% |
| 0.1 | 32 | 0.086 | 3.4% | 15.7% |
| 0.1 | 50 | 0.055 | 3.5% | 11.2% |
| 0.1 | 100 | 0.028 | 5.9% | 5.9% |
| 0.1 | 200 | 0.014 | 3.4% | 6.0% |

### Two equal harnesses: how often a step adopts / rejects the candidate

With many tasks a step rejects more harmless changes, because every task has its own test. Such an
error costs the loop one proposal.

| Tasks | 3 runs | 5 runs | 10 runs |
|---|---|---|---|
| 8 | 1.7% / 1.4% | 1.3% / 1.1% | 2.3% / 2.3% |
| 16 | 2.3% / 3.1% | 2.0% / 2.1% | 3.2% / 5.1% |
| 32 | 3.0% / 6.9% | 3.0% / 5.5% | 2.7% / 10.7% |
| 100 | 3.4% / 21.2% | 3.7% / 14.1% | 4.2% / 27.3% |

### One success rate: how often its 95% interval holds the true rate

Each task has 3 runs. Of the "nearly solved" tasks, nine in ten always pass.

| Kind of tasks | Tasks | heldfixed | Percentile bootstrap |
|---|---|---|---|
| any difficulty | 8 | 99% | 92% |
| any difficulty | 16 | 97% | 94% |
| any difficulty | 32 | 96% | 94% |
| any difficulty | 100 | 94% | 94% |
| nearly solved | 8 | 100% | 49% |
| nearly solved | 16 | 100% | 78% |
| nearly solved | 32 | 100% | 86% |
| nearly solved | 100 | 97% | 92% |

### A judge and some labels: how often the 95% interval holds the true rate

The judge grades 100 tasks. It passes 95% of the good ones and 10% of the bad ones.

| True rate | Labels | heldfixed | PPI++ as published | Labels only | Judge only |
|---|---|---|---|---|---|
| 0.5 | 10 | 99%, 0.55 wide | 89%, 0.33 wide | 98%, 0.63 wide | 90%, 0.20 wide |
| 0.5 | 20 | 98%, 0.35 wide | 92%, 0.28 wide | 96%, 0.44 wide | 90%, 0.20 wide |
| 0.5 | 40 | 96%, 0.25 wide | 93%, 0.23 wide | 96%, 0.31 wide | 90%, 0.20 wide |
| 0.8 | 10 | 100%, 0.46 wide | 89%, 0.26 wide | 99%, 0.51 wide | 93%, 0.16 wide |
| 0.8 | 20 | 99%, 0.31 wide | 90%, 0.23 wide | 98%, 0.37 wide | 93%, 0.16 wide |
| 0.8 | 40 | 97%, 0.21 wide | 93%, 0.19 wide | 96%, 0.26 wide | 93%, 0.16 wide |
| 0.95 | 10 | 100%, 0.32 wide | 35%, 0.10 wide | 100%, 0.34 wide | 67%, 0.12 wide |
| 0.95 | 20 | 100%, 0.20 wide | 62%, 0.11 wide | 100%, 0.22 wide | 67%, 0.12 wide |
| 0.95 | 40 | 99%, 0.14 wide | 86%, 0.10 wide | 100%, 0.15 wide | 67%, 0.12 wide |
