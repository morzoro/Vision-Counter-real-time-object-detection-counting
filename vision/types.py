"""Shared data types."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    """One detected (and ideally tracked) object in a frame."""

    track_id: int | None
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass(frozen=True)
class CrossingEvent:
    """An object crossed the counting line."""

    track_id: int
    label: str
    direction: str  # "in" or "out"
    timestamp: float
