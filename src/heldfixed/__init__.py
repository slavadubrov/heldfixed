"""Evaluate an agent harness with the model held fixed."""

from importlib.metadata import version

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
    judge,
    judged,
    never,
    never_says,
    no_repeats,
    only,
    says,
    state,
)
from heldfixed.decisions import Comparison, Rank, compare, rank
from heldfixed.findings import Finding, lint
from heldfixed.judges import agreement, corrected_mean
from heldfixed.metrics import (
    by_harness,
    summarize,
)
from heldfixed.report import comparison, digest, ranking, table, tag_table
from heldfixed.runner import (
    load_runs,
    run,
    save_run,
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
    "compare",
    "comparison",
    "corrected_mean",
    "did",
    "digest",
    "ended",
    "judge",
    "judged",
    "lint",
    "load_runs",
    "never",
    "never_says",
    "no_repeats",
    "only",
    "rank",
    "ranking",
    "run",
    "save_run",
    "says",
    "state",
    "summarize",
    "table",
    "tag_table",
]
