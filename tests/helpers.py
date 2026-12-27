from heldfixed import Action, Episode, Task, UseCase, state

REFUND = Action("refund", {"order": "A1", "cents": 4800})


def task(*checks, id="t", **more):
    return Task(id, f"input of {id}", tuple(checks), **more)


def grades_for(pattern, harness="h", cost=0.001, clusters=None, **more):
    """The use case and the grades for ``pattern``: task id -> pass or fail per trial."""
    clusters = clusters or {}
    tasks = [task(state(), id=t, cluster=clusters.get(t, "")) for t in pattern]
    uc = UseCase("u", tasks, **more)
    episodes = [
        Episode(t, harness, i, state_ok=ok, cost_usd=cost, latency_s=1.0)
        for t, oks in pattern.items()
        for i, ok in enumerate(oks)
    ]
    return uc, uc.grade(episodes)
