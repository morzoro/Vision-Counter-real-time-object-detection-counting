"""Background worker: read video -> detect -> count -> annotate -> publish stats."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any

import cv2
import numpy as np

from .confirm import ConfirmationFilter
from .counter import LineCounter, count_by_label
from .detectors import Detector
from .types import CrossingEvent, Detection

log = logging.getLogger(__name__)

# Fixed colour per class (BGR) so the same class always looks the same.
_PALETTE = [(255, 144, 30), (60, 180, 75), (48, 130, 245), (180, 30, 145), (200, 200, 0), (0, 215, 255)]


def _color(label: str) -> tuple[int, int, int]:
    return _PALETTE[sum(map(ord, label)) % len(_PALETTE)]


def parse_source(source: str) -> int | str:
    """'0' -> webcam 0, anything else is a file path / RTSP / HTTP URL."""
    return int(source) if source.isdigit() else source


class VideoPipeline(threading.Thread):
    def __init__(
        self,
        source: str,
        detector: Detector,
        line: tuple[float, float, float, float] | None = (0.0, 0.5, 1.0, 0.5),
        loop: bool = False,
        count_conf: float = 0.7,
        min_frames: int = 5,
        history_seconds: int = 900,
        jpeg_quality: int = 80,
    ):
        super().__init__(daemon=True)
        self.source = parse_source(source)
        self.detector = detector
        self.line_norm = line  # x1, y1, x2, y2 as fractions of frame size; None disables line counting
        self.loop = loop
        self.jpeg_quality = jpeg_quality
        self.confirm = ConfirmationFilter(count_conf, min_frames)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._jpeg: bytes | None = None
        self._frame_id = 0
        self._new_frame = threading.Condition(self._lock)

        self.line_counter: LineCounter | None = None
        self.current: dict[str, int] = {}
        self.peak: dict[str, int] = {}
        self.events: deque[CrossingEvent] = deque(maxlen=100)
        self.history: deque[dict[str, Any]] = deque(maxlen=history_seconds)
        self.fps = 0.0
        self.pending_count = 0
        self.frame_size: tuple[int, int] | None = None
        self.started_at = time.time()
        self.status = "starting"
        self.error: str | None = None

    # ------------------------------------------------------------------ public API
    def stop(self) -> None:
        self._stop_event.set()

    def latest_jpeg(self, after_id: int, timeout: float = 1.0) -> tuple[int, bytes | None]:
        """Block until a frame newer than ``after_id`` exists (for MJPEG streaming)."""
        with self._new_frame:
            self._new_frame.wait_for(lambda: self._frame_id > after_id or self._stop_event.is_set(), timeout)
            return self._frame_id, self._jpeg

    def stats(self) -> dict[str, Any]:
        with self._lock:
            totals = self.line_counter.snapshot() if self.line_counter else {}
            return {
                "status": self.status,
                "error": self.error,
                "source": str(self.source),
                "fps": round(self.fps, 1),
                "frame_size": self.frame_size,
                "uptime_s": int(time.time() - self.started_at),
                "current": dict(self.current),
                "peak": dict(self.peak),
                "line_enabled": self.line_norm is not None,
                "count_conf": self.confirm.min_conf,
                "min_frames": self.confirm.min_frames,
                "pending": self.pending_count,
                "totals": totals,
                "events": [
                    {"t": e.timestamp, "id": e.track_id, "label": e.label, "dir": e.direction}
                    for e in reversed(self.events)
                ][:25],
            }

    def history_list(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.history)

    def all_events(self) -> list[CrossingEvent]:
        with self._lock:
            return list(self.events)

    def reset(self) -> None:
        with self._lock:
            if self.line_counter:
                self.line_counter.reset()
            self.events.clear()
            self.history.clear()
            self.peak.clear()

    # ------------------------------------------------------------------ worker
    def run(self) -> None:
        try:
            self._run()
        except Exception as exc:  # keep the web server alive and show the error in the dashboard
            log.exception("Pipeline crashed")
            with self._lock:
                self.status, self.error = "error", str(exc)

    def _run(self) -> None:
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source}")
        is_file = isinstance(self.source, str) and not self.source.lower().startswith(("rtsp://", "http://", "https://"))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 0
        min_frame_time = 1.0 / src_fps if is_file and 0 < src_fps < 240 else 0.0

        with self._lock:
            self.status = "running"
        last_hist = 0.0
        t_prev = time.perf_counter()

        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                if is_file and self.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                with self._lock:
                    self.status = "finished" if is_file else "disconnected"
                break

            if self.line_counter is None and self.line_norm is not None:
                h, w = frame.shape[:2]
                x1, y1, x2, y2 = self.line_norm
                self.line_counter = LineCounter((x1 * w, y1 * h), (x2 * w, y2 * h))

            detections = self.detector(frame)
            now = time.time()
            confirmed, pending = self.confirm.update(detections)
            current = count_by_label(confirmed)  # only objects the model is sure about

            with self._lock:
                self.pending_count = len(pending)
                events = (
                    self.line_counter.update(detections, now, allowed={d.track_id for d in confirmed})
                    if self.line_counter else []
                )
                self.events.extend(events)
                self.current = current
                for k, v in current.items():
                    self.peak[k] = max(self.peak.get(k, 0), v)
                self.frame_size = (frame.shape[1], frame.shape[0])
                if now - last_hist >= 1.0:
                    self.history.append({"t": now, "current": dict(current)})
                    last_hist = now

            annotated = self._annotate(frame, confirmed, pending, current)
            ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            t_now = time.perf_counter()
            with self._new_frame:
                if ok:
                    self._jpeg = buf.tobytes()
                    self._frame_id += 1
                inst = 1.0 / max(t_now - t_prev, 1e-6)
                self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
                self._new_frame.notify_all()
            t_prev = t_now

            # play files at their native speed when processing is faster than real time
            spare = min_frame_time - (time.perf_counter() - t0)
            if spare > 0:
                time.sleep(spare)

        cap.release()
        with self._new_frame:
            self._new_frame.notify_all()

    # ------------------------------------------------------------------ drawing
    def _annotate(
        self, frame: np.ndarray, confirmed: list[Detection], pending: list[Detection], current: dict[str, int]
    ) -> np.ndarray:
        out = frame.copy()
        # not-yet-sure detections: thin grey dashed box, not counted
        for d in pending:
            x1, y1, x2, y2 = map(int, d.box)
            for i in range(x1, x2, 12):
                cv2.line(out, (i, y1), (min(i + 6, x2), y1), (150, 150, 150), 1)
                cv2.line(out, (i, y2), (min(i + 6, x2), y2), (150, 150, 150), 1)
            for j in range(y1, y2, 12):
                cv2.line(out, (x1, j), (x1, min(j + 6, y2)), (150, 150, 150), 1)
                cv2.line(out, (x2, j), (x2, min(j + 6, y2)), (150, 150, 150), 1)
            cv2.putText(out, f"{d.label}? {d.confidence:.2f}", (x1 + 2, max(y1 - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
        for d in confirmed:
            x1, y1, x2, y2 = map(int, d.box)
            col = _color(d.label)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
            tag = f"{d.label} #{d.track_id}" if d.track_id is not None else d.label
            tag += f" {d.confidence:.2f}" if d.confidence < 1 else ""
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), col, -1)
            cv2.putText(out, tag, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cx, cy = map(int, d.center)
            cv2.circle(out, (cx, cy), 3, col, -1)

        if self.line_counter:
            p1 = tuple(map(int, self.line_counter.start))
            p2 = tuple(map(int, self.line_counter.end))
            cv2.line(out, p1, p2, (0, 255, 255), 2, cv2.LINE_AA)

        # small HUD in the corner
        lines = [f"FPS {self.fps:4.1f}"] + [f"{k}: {v}" for k, v in sorted(current.items())]
        cv2.rectangle(out, (8, 8), (180, 14 + 20 * len(lines)), (0, 0, 0), -1)
        for i, text in enumerate(lines):
            cv2.putText(out, text, (14, 26 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return out
