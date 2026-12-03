"""Real-time object detection & counting dashboard.

    python app.py --source 0                                # webcam
    python app.py --source traffic.mp4 --classes car truck bus --loop
    python app.py --source rtsp://user:pass@cam/stream --classes person
    python app.py --source video.mp4 --detector motion      # no YOLO needed

Then open http://localhost:8000
"""
from __future__ import annotations

import argparse
import csv
import io
import logging
from datetime import datetime

from flask import Flask, Response, jsonify, render_template

from vision.pipeline import VideoPipeline


def build_detector(args: argparse.Namespace):
    if args.detector == "motion":
        from vision.detectors import MotionDetector

        return MotionDetector(min_area=args.min_area)
    from vision.detectors import YoloDetector

    return YoloDetector(
        model=args.model, classes=args.classes, conf=args.conf, imgsz=args.imgsz, device=args.device
    )


def create_app(pipeline: VideoPipeline, title: str = "Vision Counter") -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return render_template("index.html", title=title)

    @app.get("/video_feed")
    def video_feed():
        def stream():
            last = 0
            while True:
                last, jpeg = pipeline.latest_jpeg(last)
                if jpeg is None:
                    if not pipeline.is_alive():
                        return
                    continue
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                if not pipeline.is_alive():
                    return

        return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/stats")
    def stats():
        return jsonify(pipeline.stats())

    @app.get("/api/history")
    def history():
        return jsonify(pipeline.history_list())

    @app.post("/api/reset")
    def reset():
        pipeline.reset()
        return jsonify({"ok": True})

    @app.get("/export.csv")
    def export_csv():
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["timestamp", "label", "count_in_frame"])
        for row in pipeline.history_list():
            ts = datetime.fromtimestamp(row["t"]).isoformat(timespec="seconds")
            for label, n in sorted(row["current"].items()) or [("", 0)]:
                w.writerow([ts, label, n])
        w.writerow([])
        w.writerow(["timestamp", "track_id", "label", "direction"])
        for e in pipeline.all_events():
            w.writerow([datetime.fromtimestamp(e.timestamp).isoformat(timespec="seconds"), e.track_id, e.label, e.direction])
        name = f"counts_{datetime.now():%Y%m%d_%H%M%S}.csv"
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": f"attachment; filename={name}"})

    return app


def parse_line(value: str) -> tuple[float, float, float, float] | None:
    if value.lower() == "none":
        return None
    parts = [float(v) for v in value.split(",")]
    if len(parts) != 4 or not all(0 <= v <= 1 for v in parts):
        raise argparse.ArgumentTypeError("line must be x1,y1,x2,y2 as fractions 0..1, or 'none'")
    return tuple(parts)  # type: ignore[return-value]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0", help="webcam index, video file, or RTSP/HTTP URL (default: 0)")
    p.add_argument("--detector", choices=["yolo", "motion"], default="yolo")
    p.add_argument("--model", default="yolo11n.pt", help="YOLO weights, e.g. yolo11n.pt, yolo11s.pt or your own best.pt")
    p.add_argument("--classes", nargs="*", default=["person", "car"], help="class names to keep (empty = all)")
    p.add_argument("--conf", type=float, default=0.35,
                   help="detection threshold - boxes above it are shown and tracked (default 0.35)")
    p.add_argument("--count-conf", type=float, default=0.7,
                   help="an object is counted only when its confidence is at least this (default 0.7)")
    p.add_argument("--min-frames", type=int, default=5,
                   help="... and only after it was seen that sure in N consecutive frames (default 5)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None, help="'cpu', '0' (CUDA), 'mps' ... default: auto")
    p.add_argument("--line", type=parse_line, default=(0.0, 0.55, 1.0, 0.55),
                   help="counting line x1,y1,x2,y2 (fractions of frame) or 'none' (default: horizontal at 55%%)")
    p.add_argument("--min-area", type=int, default=800, help="motion detector: minimal blob area in px")
    p.add_argument("--loop", action="store_true", help="restart video file when it ends")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--title", default="Vision Counter")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pipeline = VideoPipeline(args.source, build_detector(args), line=args.line, loop=args.loop,
                             count_conf=args.count_conf, min_frames=args.min_frames)
    pipeline.start()
    app = create_app(pipeline, args.title)
    logging.info("Dashboard: http://%s:%d", args.host, args.port)
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
