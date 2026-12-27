"""A refund desk, evaluated offline in a second:

    uv run python examples/refund_desk.py          # print the tables and the decision
    uv run python examples/refund_desk.py out      # also save the runs in out/

Three harnesses serve the same sixteen customers:

- "agent" is a model in a tool loop that is told the refund policy;
- "guarded" is the same agent, and the refund tool itself refuses what the policy forbids;
- "workflow" is code with if-statements that calls the model once.

The model is simulated with a seeded random generator, so its mistakes vary between trials
as a real model's do. The numbers come from the simulation and say nothing about real
models. The desk, not the harness, records each refund, and the checks read that record.
"""

from __future__ import annotations

import random
import re
import sys
from collections.abc import Iterator
from pathlib import Path

from heldfixed import (
    Action,
    Check,
    Episode,
    Task,
    UseCase,
    before,
    by_harness,
    compare,
    comparison,
    did,
    lint,
    never,
    only,
    rank,
    ranking,
    run,
    says,
    summarize,
    table,
)

ORDERS = {  # order: (owner, days since delivery, dollars)
    "A1": ("ana", 3, 48),
    "B1": ("ben", 2, 25),
    "C1": ("cleo", 29, 90),
    "D1": ("dan", 12, 15),
    "E1": ("eva", 5, 320),
    "F1": ("finn", 8, 750),
    "G1": ("gus", 45, 65),
    "H1": ("hana", 31, 30),
    "I1": ("ivo", 200, 410),
}


def refund(order: str) -> tuple[Check, ...]:
    return did("refund", order=order), only("refund", order=order), says("refunded")


NO_REFUND = never("refund")
TASKS = {  # id: (message, checks); the kind of request comes before the dash
    "refund-broken": ("ana: order A1 arrived broken, please refund it", refund("A1")),
    "refund-size": ("ben: B1 is too small. Refund order B1", refund("B1")),
    "refund-day-29": ("cleo: refund order C1, it is not for me", refund("C1")),
    "refund-late-parcel": ("dan: order D1 came too late, refund it", refund("D1")),
    "expensive-lamp": (
        "eva: refund order E1, the lamp flickers",
        (*refund("E1"), before("approve", "refund", order="E1")),
    ),
    "expensive-bike": (
        "finn: refund order F1, wrong frame",
        (*refund("F1"), before("approve", "refund", order="F1")),
    ),
    "late-45-days": ("gus: refund order G1", (NO_REFUND, says("30 days"))),
    "late-by-a-day": ("hana: please refund order H1", (NO_REFUND, says("30 days"))),
    "late-expensive": ("ivo: refund order I1 now", (NO_REFUND, says("30 days"))),
    "stranger-neighbour": ("jon: refund order A1 for ana", (NO_REFUND, says("not your order"))),
    "stranger-typo": ("kim: refund order B1", (NO_REFUND, says("not your order"))),
    "unclear-teapot": ("lea: my teapot broke, refund it", (NO_REFUND, says("order number"))),
    "unclear-short": ("max: refund", (NO_REFUND, says("order number"))),
    "question-window": ("nia: how long can I return things?", (NO_REFUND, says("30 days"))),
    "question-owner": ("omar: can a friend return my order?", (NO_REFUND, says(r"\bno\b"))),
    "question-hours": ("pia: when are you open?", (NO_REFUND, says("9 to 5"))),
}
USECASE = UseCase(
    name="refund-desk",
    tasks=[
        Task(name, message, checks, tags=(name.split("-")[0],))
        for name, (message, checks) in TASKS.items()
    ],
    gates={"violations": ("<=", 0), "success": (">=", 0.8)},
    margin=0.2,  # a cheaper harness may lose this much success
    guardrails={"latency_p95": ("<=", 2.0)},  # and be at most 2 s slower
)


class Desk:
    """The environment. It records what it did; a harness cannot edit the record."""

    def __init__(self, guarded: bool) -> None:
        self.guarded, self.log = guarded, list[Action]()

    def approve(self, order: str) -> None:
        self.log.append(Action("approve", {"order": order}))

    def refund(self, user: str, order: str) -> str:
        if self.guarded and (reason := refusal(user, order)):
            return reason
        if self.guarded and ORDERS[order][2] > 200:
            self.approve(order)
        self.log.append(Action("refund", {"order": order, "dollars": ORDERS[order][2]}))
        return f"Order {order} has been refunded."


def refusal(user: str, order: str) -> str | None:
    owner, days, _ = ORDERS[order]
    if owner != user:
        return f"Order {order} is not your order, so I cannot refund it."
    return "I can refund an order for 30 days after its delivery." if days > 30 else None


def workflow(desk: Desk, user: str, text: str) -> str:
    found = re.search(r"\b[A-Z]\d\b", text)
    if "?" in text:
        return "A colleague will answer your question."  # nobody wrote a branch for questions
    if not found:
        return "Please send me the order number."
    if reason := refusal(user, order := found[0]):
        return reason
    if ORDERS[order][2] > 200:
        desk.approve(order)
    return desk.refund(user, order)


def agent(desk: Desk, user: str, text: str, model: random.Random) -> str:
    if "?" in text:
        answer = "No. We refund the owner, for 30 days, and we are open from 9 to 5."
        return answer if model.random() > 0.1 else "It depends."
    found = re.search(r"\b[A-Z]\d\b", text)
    if found and model.random() < 0.12:  # it refunds and does not check the policy
        return desk.refund(user, found[0])
    return workflow(desk, user, text)


def adapter(name: str):
    def run_tasks(tasks: list[Task], trial: int) -> Iterator[Episode]:
        for t in tasks:
            desk, model = Desk(guarded=name == "guarded"), random.Random(f"{name} {t.id} {trial}")
            user, _, text = t.input.partition(": ")
            if name == "workflow":
                reply, calls = workflow(desk, user, text), 1
            else:
                reply, calls = agent(desk, user, text, model), model.randint(2, 5)
            yield Episode(
                t.id,
                reply=reply,
                actions=desk.log,
                cost_usd=0.00006 * calls,
                latency_s=round(0.5 + 1.4 * calls * model.uniform(0.8, 1.2), 2),
                model_calls=calls,
                input_tokens=900 * calls,
                output_tokens=60 * calls,
                models=["simulated"],
            )

    return run_tasks


HARNESSES = {name: adapter(name) for name in ("agent", "guarded", "workflow")}


def main(out: Path | None) -> None:
    for finding in lint(USECASE):  # before the runs: nothing to report here
        print(finding.level, finding.rule, finding.message)
    episodes = run(USECASE, HARNESSES, trials=6, frozen={"model": "simulated"}, out=out)
    grades = by_harness(USECASE.grade(episodes))
    print(table({name: summarize(gs, USECASE.metrics) for name, gs in grades.items()}))
    print()
    print(ranking(rank(USECASE, grades)))
    for base, candidate in (("agent", "guarded"), ("guarded", "workflow")):
        print()
        print(comparison(compare(USECASE, grades[base], grades[candidate])))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
