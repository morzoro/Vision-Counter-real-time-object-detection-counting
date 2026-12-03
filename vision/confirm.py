"""Confirmation filter: count an object only when the model is sure about it.

A tracked object becomes *confirmed* after it was detected with confidence
>= ``min_conf`` in ``min_frames`` consecutive frames. Once confirmed it stays
confirmed while its track is alive (so a single blurry frame does not make it
disappear from the counts). Untracked detections need only ``min_conf``.
"""
from __future__ import annotations

from typing import Iterable

from .types import Detection


class ConfirmationFilter:
    def __init__(self, min_conf: float = 0.7, min_frames: int = 5, forget_after: int = 30):
        self.min_conf = min_conf
        self.min_frames = max(1, min_frames)
        self.forget_after = forget_after
        self._streak: dict[int, int] = {}
        self._confirmed: set[int] = set()
        self._last_seen: dict[int, int] = {}
        self._frame = 0

    def update(self, detections: Iterable[Detection]) -> tuple[list[Detection], list[Detection]]:
        """Return (confirmed, unconfirmed) detections for this frame."""
        self._frame += 1
        confirmed: list[Detection] = []
        pending: list[Detection] = []
        for d in detections:
            sure = d.confidence >= self.min_conf
            if d.track_id is None:
                (confirmed if sure else pending).append(d)
                continue
            tid = d.track_id
            self._last_seen[tid] = self._frame
            self._streak[tid] = self._streak.get(tid, 0) + 1 if sure else 0
            if self._streak[tid] >= self.min_frames:
                self._confirmed.add(tid)
            (confirmed if tid in self._confirmed else pending).append(d)
        self._forget_stale()
        return confirmed, pending

    def _forget_stale(self) -> None:
        for tid in [t for t, f in self._last_seen.items() if self._frame - f > self.forget_after]:
            self._last_seen.pop(tid, None)
            self._streak.pop(tid, None)
            self._confirmed.discard(tid)
