"""Two SVG figures: the frontier of two metrics, and a map of where each harness fails."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from html import escape
from itertools import pairwise
from math import ceil, floor, hypot, isfinite, log10
from typing import Any, NamedTuple

from heldfixed.core import RUN_ERROR, Grade, Verdict
from heldfixed.metrics import measured, pareto
from heldfixed.report import LABELS

RED, PINK, GREEN, GREY = "#c2185b", "#fce4ec", "#2e7d32", "#9e9e9e"
CHAR = 7.2  # the width of a character of 13 pixels
# Dark colours for a reader whose system prefers them; the attributes hold the light ones.
_DARK = (
    "<style>@media (prefers-color-scheme:dark){svg{fill:#e6edf3}.bg{fill:#0d1117}"
    ".mut{fill:#9da7b3}.grid{stroke:#30363d}.off{fill:#c9d1d9}.offl{stroke:#c9d1d9}"
    ".hot{fill:#ff6fb6}.hotl{stroke:#ff6fb6}.halo{stroke:#0d1117}}</style>"
)


def _svg(width: float, height: float, left: float, title: str, parts: Iterable[str]) -> str:
    """A figure with its title, in ASCII, which every encoding of a file can hold."""
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
        f'role="img" font-family="system-ui, sans-serif" font-size="13" fill="#222">',
        f"<title>{_esc(title)}</title>",
        _DARK,
        f'<rect class="bg" width="{width:.0f}" height="{height:.0f}" fill="#fff"/>',
        f'<text x="{left}" y="24" font-size="15" font-weight="600">{_esc(title)}</text>',
        *parts,
        "</svg>",
    ]
    return "\n".join(lines).encode("ascii", "xmlcharrefreplace").decode() + "\n"


def _esc(text: str) -> str:
    """Escaped for XML, without the characters XML 1.0 forbids."""
    return escape(re.sub("[^\t\n\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]", "", text))


# -- the frontier ---------------------------------------------------------------------------

WIDTH, HEIGHT = 640, 452
LEFT, TOP, RIGHT, BOTTOM = 76, 76, 600, 396  # the plot inside the figure
Box = tuple[float, float, float, float]  # left, top, right, bottom


def frontier_svg(
    summaries: Mapping[str, Mapping[str, Any]],
    x: str,
    y: str,
    *,
    lower: Iterable[str] = (),
    title: str = "",
    zero: bool = True,
) -> str:
    """Every harness that has both metrics, with each metric's 95% interval as an error
    bar and a line through the frontier (metrics.pareto). A harness without one of the
    metrics is named under the title. ``zero=False`` starts each axis just below the
    data instead of at zero, to tell close variants apart."""
    known = {
        name: s
        for name, s in summaries.items()
        if measured(s, x) is not None and measured(s, y) is not None
    }
    if not known:
        raise ValueError(f"no harness has both {x} and {y}")
    best = pareto(known, x, y, lower=lower)
    across = _Axis(x, known.values(), zero, LEFT, RIGHT)
    up = _Axis(y, known.values(), zero, BOTTOM, TOP)
    marks = [
        _Mark(n, across.at(s[x]), up.at(s[y]), across.bar(s), up.bar(s), n in best)
        for n, s in known.items()
    ]
    line = [(across.at(a), up.at(b)) for a, b in sorted((known[n][x], known[n][y]) for n in best)]
    note = f'<text x="{LEFT}" y="{{}}" class="mut" fill="#666">{{}}</text>'
    bars = (
        f'Bars: 95% intervals over tasks. <tspan class="hot" fill="{RED}">Pink: no other harness'
        " beats it on both.</tspan>"
    )
    notes = [note.format(44, bars)]
    if absent := ", ".join(name for name in summaries if name not in known):
        text = f"Left out, a metric is missing or incomplete: {absent}"
        notes.append(note.format(62, _esc(_cut(text, int((WIDTH - LEFT) / CHAR)))))
    points = " ".join(f"{a:.1f},{b:.1f}" for a, b in line)
    parts = [
        *notes,
        *_grid(across, up),
        f'<polyline class="hotl" fill="none" stroke="{RED}" stroke-width="2" points="{points}"/>',
        *(part for m in marks for part in _drawn(m)),
        *_labels(marks, line),  # last, so that no mark covers a label
    ]
    title = title or f"{up.label} against {across.label}"
    return _svg(WIDTH, HEIGHT, LEFT, title, parts)


class _Axis:
    """A metric along one side of the plot, between two pixels. The axis goes from a tick at
    or below the values and their intervals to one at or above them."""

    def __init__(
        self, metric: str, sums: Iterable[Mapping[str, Any]], zero: bool, start: int, end: int
    ) -> None:
        self.metric, self.label = metric, LABELS.get(metric, metric)
        self.start, self.end = start, end
        ends = [v for s in sums for v in (s[metric], *(s.get(f"{metric}_ci") or ())) if isfinite(v)]
        lo, hi = min(ends), max(ends)
        if zero:
            lo, hi = min(lo, 0.0), max(hi, 0.0)
        if hi <= lo:  # one value: give it room
            pad = abs(hi) * 0.1 or 0.5
            lo, hi = (0.0, 1.0) if zero and hi == 0 else (lo - pad, hi + pad)
        self.step = _nice((hi - lo) / 5)
        self.lo = floor(lo / self.step + 1e-9) * self.step
        self.hi = ceil(hi / self.step - 1e-9) * self.step

    def at(self, value: float) -> float:
        return self.start + (value - self.lo) / (self.hi - self.lo) * (self.end - self.start)

    def bar(self, summary: Mapping[str, Any]) -> tuple[float, float] | None:
        ci = summary.get(f"{self.metric}_ci")
        return (self.at(ci[0]), self.at(ci[1])) if ci else None

    def ticks(self) -> Iterator[tuple[float, str]]:
        """Each tick with the fewest decimals that show all of them exactly."""
        step = self.step
        decimals = next((d for d in range(9) if abs(round(step, d) - step) < 1e-9 * step), 8)
        for i in range(round((self.hi - self.lo) / step) + 1):
            v = self.lo + i * step
            yield self.at(v), f"{0.0 if abs(v) < step * 1e-9 else v:.{decimals}f}"


def _nice(v: float) -> float:
    """The smallest of 1, 2, 2.5 or 5 times a power of ten that is at least v."""
    mag = 10 ** floor(log10(v))
    return next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= v * (1 - 1e-9))


class _Mark(NamedTuple):
    """A harness in the plot, in pixels."""

    name: str
    x: float
    y: float
    across: tuple[float, float] | None  # the ends of its intervals
    up: tuple[float, float] | None
    best: bool  # on the frontier


def _grid(across: _Axis, up: _Axis) -> Iterator[str]:
    for x, text in across.ticks():
        yield f'<path class="grid" d="M{x:.1f} {TOP}V{BOTTOM}" stroke="#e6e6e6"/>'
        yield (
            f'<text x="{x:.1f}" y="{BOTTOM + 18}" text-anchor="middle" class="mut" '
            f'fill="#666">{text}</text>'
        )
    for y, text in up.ticks():
        yield f'<path class="grid" d="M{LEFT} {y:.1f}H{RIGHT}" stroke="#e6e6e6"/>'
        yield (
            f'<text x="{LEFT - 8}" y="{y + 4:.1f}" text-anchor="end" class="mut" '
            f'fill="#666">{text}</text>'
        )
    bottom = f'x="{(LEFT + RIGHT) / 2}" y="{HEIGHT - 14}"'
    side = f'transform="translate(20 {(TOP + BOTTOM) / 2}) rotate(-90)"'
    for at, axis in ((bottom, across), (side, up)):
        yield f'<text {at} text-anchor="middle">{_esc(axis.label)}</text>'


def _drawn(m: _Mark) -> Iterator[str]:
    cls, color = ("hot", RED) if m.best else ("off", "#444")
    bars = []
    if m.across:
        a, b = m.across
        bars.append(f"M{a:.1f} {m.y:.1f}H{b:.1f}M{a:.1f} {m.y - 3:.1f}v6M{b:.1f} {m.y - 3:.1f}v6")
    if m.up:
        a, b = m.up
        bars.append(f"M{m.x:.1f} {a:.1f}V{b:.1f}M{m.x - 3:.1f} {a:.1f}h6M{m.x - 3:.1f} {b:.1f}h6")
    for d in bars:
        yield f'<path class="{cls}l" d="{d}" stroke="{color}"/>'
    yield f'<circle class="{cls}" cx="{m.x:.1f}" cy="{m.y:.1f}" r="4.5" fill="{color}"/>'


def _labels(marks: Sequence[_Mark], line: Sequence[tuple[float, float]]) -> Iterator[str]:
    """The names, each at the nearest place around its mark that covers no mark, no part of
    the frontier line and no earlier name, and stays in the frame."""
    taken = [*_covered(marks, line)]
    frame = (LEFT + 2, TOP - 10, WIDTH - 4, BOTTOM - 2)
    for m in marks:
        width = CHAR * len(m.name)
        free = (
            (x, y)
            for x, y in _places(m.x, m.y, width)
            if _inside(box := _box(x, y, width), frame) and not any(_overlap(box, t) for t in taken)
        )
        x, y = next(free, (min(m.x + 8, WIDTH - 4 - width), m.y - 8))
        box = _box(x, y, width)
        taken.append(box)
        near = min(max(m.x, box[0]), box[2]), min(max(m.y, box[1]), box[3])
        if hypot(near[0] - m.x, near[1] - m.y) > 14:  # far from its mark: a line joins them
            yield f'<path d="M{m.x:.1f} {m.y:.1f}L{near[0]:.1f} {near[1]:.1f}" stroke="#bbb"/>'
        yield (
            f'<text class="halo {"hot" if m.best else "off"}" x="{x:.1f}" y="{y:.1f}" '
            f'fill="{RED if m.best else "#444"}" stroke="#fff" stroke-width="3" '
            f'stroke-linejoin="round" paint-order="stroke">{_esc(m.name)}</text>'
        )


def _covered(marks: Sequence[_Mark], line: Sequence[tuple[float, float]]) -> Iterator[Box]:
    """What the marks, their bars and the frontier line cover."""
    for m in marks:
        yield m.x - 6, m.y - 6, m.x + 6, m.y + 6
        if m.across:
            yield m.across[0], m.y - 2, m.across[1], m.y + 2
        if m.up:
            yield m.x - 2, m.up[1], m.x + 2, m.up[0]
    for (ax, ay), (bx, by) in pairwise(line):
        n = max(1, int(hypot(bx - ax, by - ay) / 8))  # small boxes along the line
        for i in range(n + 1):
            u, v = ax + (bx - ax) * i / n, ay + (by - ay) * i / n
            yield u - 2, v - 2, u + 2, v + 2


def _places(x: float, y: float, width: float) -> Iterator[tuple[float, float]]:
    """Places for a name around a mark, as (left, baseline), nearest first: the four
    diagonals, then beside, above and below, at growing distances."""
    for r in (9, 22, 36, 52, 70, 90):
        d = r * 0.7
        yield x + d, y - d
        yield x + d, y + d + 9
        yield x - d - width, y - d
        yield x - d - width, y + d + 9
        yield x + r, y + 4
        yield x - r - width, y + 4
        yield x - width / 2, y - r - 2
        yield x - width / 2, y + r + 11


def _box(left: float, baseline: float, width: float) -> Box:
    return (left - 1, baseline - 11, left + width + 1, baseline + 3)


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _inside(a: Box, frame: Box) -> bool:
    return frame[0] <= a[0] and frame[1] <= a[1] and a[2] <= frame[2] and a[3] <= frame[3]


# -- the failure map ------------------------------------------------------------------------

SIZE, PITCH = 13, 16  # a cell, and the step of the grid
MARGIN = 16
Cells = dict[tuple[str, str, str], list[Verdict]]  # harness, task, column: one per run


def check_kind(name: str) -> str:
    """The column a check falls in: its name without arguments, so "did refund(order='A1')"
    and "did refund(order='B1')" share the column "did refund"."""
    return name.split("(", 1)[0].strip()


def failure_map_svg(
    grades: Mapping[str, Sequence[Grade]],
    *,
    by: str = "checks",
    group: Callable[[str], str] = check_kind,
    title: str = "",
) -> str:
    """Where each harness fails: one row per task and, in a panel per harness, one column
    per kind of check (``by="checks"``) or per run (``by="runs"``). A cell shows the share
    of the task's runs that failed there; hovering over it gives the count."""
    if by not in ("checks", "runs"):
        raise ValueError("by must be 'checks' or 'runs'")
    tasks = list(dict.fromkeys(g.task.id for gs in grades.values() for g in gs))
    cols, cells = _failure_cells(grades, by, group)
    if not cols:
        raise ValueError("no graded runs with a check")
    title = title or f"Where each harness fails, by {'check' if by == 'checks' else 'run'}"
    names = MARGIN + CHAR * min(44, max(map(len, tasks)))
    panel = {h: max(len(cols) * PITCH, CHAR * len(h)) + 28 for h in grades}
    top = 106 + (CHAR * max(len(_cut(c, 28)) for c in cols) if by == "checks" else 14)
    legend, end = _legend(by)
    parts = [*legend]
    for i, task in enumerate(tasks):
        y = top + i * PITCH + 11
        text = _esc(_cut(task, 44))
        parts.append(f'<text x="{names - 10:.0f}" y="{y}" text-anchor="end">{text}</text>')
    left = names
    for harness in grades:
        parts.append(f'<text x="{left:.0f}" y="90" font-weight="600">{_esc(harness)}</text>')
        parts += _heads(cols, by, left, top)
        for i, task in enumerate(tasks):
            for j, col in enumerate(cols):
                x, y, runs = left + j * PITCH, top + i * PITCH, cells.get((harness, task, col))
                if runs:
                    parts.append(_cell(x, y, runs, f"{harness} · {task} · {col}"))
                elif by == "checks":
                    parts.append(_dot(x, y))
        left += panel[harness]
    width = max(left + MARGIN, end, 2 * MARGIN + 8 * len(title))
    return _svg(width, top + len(tasks) * PITCH + 24, MARGIN, title, parts)


def _failure_cells(
    grades: Mapping[str, Sequence[Grade]], by: str, group: Callable[[str], str]
) -> tuple[list[str], Cells]:
    """The columns, and the verdicts of each cell. A cell without a run is not there."""
    cells: Cells = defaultdict(list)
    cols: dict[str, bool] = {}  # whether a run failed there
    for harness, gs in grades.items():
        for g in gs:
            if g.dropped:
                continue
            found = _by_check(g, group) if by == "checks" else _by_run(g)
            for col, verdict in found.items():
                cells[harness, g.task.id, col].append(verdict)
                cols[col] = cols.get(col, False) or verdict is False
    if by == "runs":
        return sorted(cols, key=int), cells
    shown = [c for c in cols if c != RUN_ERROR]
    return shown + [RUN_ERROR] * cols.get(RUN_ERROR, False), cells


def _by_run(g: Grade) -> dict[str, Verdict]:
    return {str(g.episode.trial + 1): False if g.failed else None if g.unknown else True}


def _by_check(g: Grade, group: Callable[[str], str]) -> dict[str, Verdict]:
    """The verdict of each kind of check. One failure is enough for a kind to fail."""
    kinds: dict[str, Verdict] = {group(c.name): True for c in g.task.checks}
    kinds |= {group(name): None for name in g.unknown}
    kinds |= {group(name): False for name in g.failed if name != RUN_ERROR}
    return kinds | {RUN_ERROR: RUN_ERROR not in g.failed}


def _heads(cols: Sequence[str], by: str, left: float, top: float) -> Iterator[str]:
    for j, col in enumerate(cols):
        x, y = left + j * PITCH + SIZE / 2, top - 6
        if by == "checks":
            at, text = f'transform="translate({x + 4:.1f} {y:.0f}) rotate(-90)"', _cut(col, 28)
            tip = f"<title>{_esc(col)}</title>" if text != col else ""
            yield f'<text {at} class="mut" fill="#555">{tip}{_esc(text)}</text>'
        elif len(cols) <= 12 or j == 0 or (j + 1) % 5 == 0:  # not every number has room
            at = f'x="{x:.1f}" y="{y:.0f}" text-anchor="middle"'
            yield f'<text {at} class="mut" fill="#555">{col}</text>'


def _legend(by: str) -> tuple[list[str], float]:
    """The legend, and where it ends."""
    some = f'<rect y="{SIZE / 2}" width="{SIZE}" height="{SIZE / 2}" fill="{RED}"/>'
    entries = [
        (_square(0, 0, GREEN), "every run passed"),
        (_square(0, 0, PINK, stroke=RED) + some, "some runs failed"),
        (_square(0, 0, RED), "every run failed"),
        (_square(0, 0, GREY), "undecided"),
        (_dot(0, 0), "not checked on this task"),
    ]
    if by == "runs":
        entries = [(entries[0][0], "passed"), (entries[2][0], "failed"), entries[3]]
    parts, x = [], float(MARGIN)
    for glyph, text in entries:
        parts.append(f'<g transform="translate({x:.0f} 42)">{glyph}</g>')
        parts.append(f'<text x="{x + SIZE + 6:.0f}" y="53" class="mut" fill="#555">{text}</text>')
        x += SIZE + 22 + 6.6 * len(text)
    return parts, x


def _cell(x: float, y: float, runs: Sequence[Verdict], what: str) -> str:
    n, bad = len(runs), sum(v is False for v in runs)
    tip = f"<title>{_esc(f'{what}: {bad} of {n} runs failed')}</title>"
    if bad in (0, n):
        return _square(x, y, RED if bad else GREY if None in runs else GREEN, tip)
    bar = SIZE * bad / n  # the failed share fills the cell from the bottom
    at = f'x="{x}" y="{y + SIZE - bar:.1f}" width="{SIZE}" height="{bar:.1f}"'
    return f'<g>{_square(x, y, PINK, stroke=RED)}<rect {at} fill="{RED}"/>{tip}</g>'


def _square(x: float, y: float, fill: str, inner: str = "", stroke: str = "none") -> str:
    at = f'x="{x:.1f}" y="{y:.1f}" width="{SIZE}" height="{SIZE}" rx="2"'
    return f'<rect {at} fill="{fill}" stroke="{stroke}">{inner}</rect>'


def _dot(x: float, y: float) -> str:
    return f'<circle cx="{x + SIZE / 2:.1f}" cy="{y + SIZE / 2:.1f}" r="1.6" fill="{GREY}"/>'


def _cut(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"
