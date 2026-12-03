"""Detector backends.

* ``YoloDetector`` - Ultralytics YOLO + built-in ByteTrack/BoT-SORT tracking (main backend).
* ``MotionDetector`` - plain OpenCV background subtraction + centroid tracker.
  No neural network, no downloads; handy for a quick demo or CPU-only test.

Every backend is a callable ``frame -> list[Detection]``.
"""
from __future__ import annotations

import math
from typing import Protocol, Sequence

import cv2
import numpy as np

from .types import Detection


class Detector(Protocol):
    def __call__(self, frame: np.ndarray) -> list[Detection]: ...


class YoloDetector:
    def __init__(
        self,
        model: str = "yolo11n.pt",
        classes: Sequence[str] | None = None,
        conf: float = 0.35,
        imgsz: int = 640,
        device: str | None = None,
        tracker: str = "bytetrack.yaml",
    ):
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("Ultralytics is not installed: pip install -r requirements.txt") from exc

        self.model = YOLO(model)  # weights are downloaded automatically on first run
        names: dict[int, str] = self.model.names
        self.class_ids: list[int] | None = None
        if classes:
            lookup = {n.lower(): i for i, n in names.items()}
            unknown = [c for c in classes if c.lower() not in lookup]
            if unknown:
                raise SystemExit(
                    f"Unknown class(es) {unknown}. Model knows: {', '.join(sorted(lookup))}"
                )
            self.class_ids = [lookup[c.lower()] for c in classes]
        self.names = names
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.tracker = tracker

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        result = self.model.track(
            frame,
            persist=True,  # keep track IDs between calls
            classes=self.class_ids,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            tracker=self.tracker,
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int).tolist() if boxes.id is not None else [None] * len(cls)
        return [
            Detection(
                track_id=None if tid is None else int(tid),
                label=self.names[int(c)],
                confidence=float(p),
                box=tuple(float(v) for v in b),
            )
            for b, c, p, tid in zip(xyxy, cls, confs, ids)
        ]


class CentroidTracker:
    """Minimal greedy nearest-centroid tracker (used by MotionDetector)."""

    def __init__(self, max_distance: float = 80.0, max_missing: int = 10):
        self.max_distance = max_distance
        self.max_missing = max_missing
        self._next_id = 1
        self._tracks: dict[int, tuple[float, float]] = {}
        self._missing: dict[int, int] = {}

    def assign(self, centers: list[tuple[float, float]]) -> list[int]:
        ids: list[int | None] = [None] * len(centers)
        pairs = sorted(
            (math.dist(c, tc), i, tid)
            for i, c in enumerate(centers)
            for tid, tc in self._tracks.items()
        )
        used_tracks: set[int] = set()
        for dist, i, tid in pairs:
            if dist > self.max_distance:
                break
            if ids[i] is None and tid not in used_tracks:
                ids[i] = tid
                used_tracks.add(tid)
        for i, c in enumerate(centers):
            if ids[i] is None:
                ids[i] = self._next_id
                self._next_id += 1
            self._tracks[ids[i]] = c
            self._missing[ids[i]] = 0
        for tid in list(self._tracks):
            if tid not in ids:
                self._missing[tid] += 1
                if self._missing[tid] > self.max_missing:
                    del self._tracks[tid], self._missing[tid]
        return ids  # type: ignore[return-value]


class MotionDetector:
    def __init__(self, min_area: int = 800, label: str = "object"):
        self.subtractor = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=True)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.min_area = min_area
        self.label = label
        self.tracker = CentroidTracker()

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        mask = self.subtractor.apply(frame)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)  # drop shadows (value 127)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            if cv2.contourArea(c) < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            boxes.append((float(x), float(y), float(x + w), float(y + h)))
        ids = self.tracker.assign([((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes])
        return [Detection(tid, self.label, 1.0, b) for tid, b in zip(ids, boxes)]
