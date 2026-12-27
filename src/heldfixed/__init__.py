"""Evaluate an agent harness with the model held fixed."""

from importlib.metadata import version

from heldfixed.compare import Comparison, Rank, compare, gate_failures, rank
from heldfixed.core import (
    Action,
    Check,
    Episode,
    Grade,
    Task,
    at_most,
    before,
    did,
    ended,
    grade,
    judge,
    judged,
    never,
    never_says,
    no_repeats,
    only,
    says,
    state,
)
from heldfixed.judges import agreement, corrected_mean
from heldfixed.lint import Finding, lint
from heldfixed.metrics import (
    by_harness,
    by_tag,
    failures,
    pareto,
    pass_at_k,
    pass_hat_k,
    summarize,
)
from heldfixed.report import comparison, digest, ranking, table, tag_table
from heldfixed.runner import (
    comparable,
    fingerprint,
    load,
    load_runs,
    run,
    save,
    save_run,
    saved_usecase,
)
from heldfixed.usecase import UseCase

__version__ = version("heldfixed")

__all__ = [
    "Action",
    "Check",
    "Comparison",
    "Episode",
    "Finding",
    "Grade",
    "Rank",
    "Task",
    "UseCase",
    "agreement",
    "at_most",
    "before",
    "by_harness",
    "by_tag",
    "comparable",
    "compare",
    "comparison",
    "corrected_mean",
    "did",
    "digest",
    "ended",
    "failures",
    "fingerprint",
    "gate_failures",
    "grade",
    "judge",
    "judged",
    "lint",
    "load",
    "load_runs",
    "never",
    "never_says",
    "no_repeats",
    "only",
    "pareto",
    "pass_at_k",
    "pass_hat_k",
    "rank",
    "ranking",
    "run",
    "save",
    "save_run",
    "saved_usecase",
    "says",
    "state",
    "summarize",
    "table",
    "tag_table",
]
