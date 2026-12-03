"""Counting logic: objects currently in frame + line-crossing counter.

Pure Python, no OpenCV/YOLO dependency, so it is easy to unit-test.
"""
from __future__ import annotations

import time
from collections import Counter, defaultdict
from typing import Iterable

from .types import CrossingEvent, Detection

Point = tuple[float, float]


def count_by_label(detections: Iterable[Detection]) -> dict[str, int]:
    """How many objects of each class are visible right now."""
    return dict(Counter(d.label for d in detections))


def _cross(o: Point, a: Point, b: Point) -> float:
    """2D cross product of (a - o) x (b - o). Sign tells which side of o->a the point b is on."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """True if segment p1-p2 properly intersects segment q1-q2."""
    d1 = _cross(q1, q2, p1)
    d2 = _cross(q1, q2, p2)
    d3 = _cross(p1, p2, q1)
    d4 = _cross(p1, p2, q2)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


class LineCounter:
    """Counts tracked objects whose center crosses a line segment.

    Direction: for a line from ``start`` to ``end``, an object moving from the
    left-hand side to the right-hand side (in image coordinates) counts as
    "in", the opposite as "out". For a horizontal line drawn left->right this
    means top->bottom = "in".

    Each track is counted at most once per direction, which suppresses
    jitter when a box hovers on the line.
    """

    def __init__(self, start: Point, end: Point, forget_after: int = 60):
        self.start = start
        self.end = end
        self.forget_after = forget_after  # frames without seeing a track before we drop it
        self.totals: dict[str, dict[str, int]] = defaultdict(lambda: {"in": 0, "out": 0})
        self._last_pos: dict[int, Point] = {}
        self._last_seen: dict[int, int] = {}
        self._counted: dict[int, set[str]] = defaultdict(set)
        self._frame = 0

    def update(
        self, detections: Iterable[Detection], now: float | None = None, allowed: set[int] | None = None
    ) -> list[CrossingEvent]:
        """Update positions of all tracks; count a crossing only for IDs in ``allowed`` (None = all)."""
        now = time.time() if now is None else now
        self._frame += 1
        events: list[CrossingEvent] = []

        for det in detections:
            if det.track_id is None:
                continue  # cannot count crossings without identity over time
            tid = det.track_id
            pos = det.center
            prev = self._last_pos.get(tid)
            if prev is not None and segments_intersect(prev, pos, self.start, self.end):
                # Positive cross product = right-hand side in image coords (y grows downwards).
                direction = "in" if _cross(self.start, self.end, pos) > 0 else "out"
                if direction not in self._counted[tid] and (allowed is None or tid in allowed):
                    self._counted[tid].add(direction)
                    self.totals[det.label][direction] += 1
                    events.append(CrossingEvent(tid, det.label, direction, now))
            self._last_pos[tid] = pos
            self._last_seen[tid] = self._frame

        self._forget_stale()
        return events

    def _forget_stale(self) -> None:
        stale = [t for t, f in self._last_seen.items() if self._frame - f > self.forget_after]
        for tid in stale:
            self._last_pos.pop(tid, None)
            self._last_seen.pop(tid, None)
            self._counted.pop(tid, None)

    def reset(self) -> None:
        self.totals.clear()
        self._last_pos.clear()
        self._last_seen.clear()
        self._counted.clear()

    def snapshot(self) -> dict[str, dict[str, int]]:
        return {label: dict(v) for label, v in self.totals.items()}
