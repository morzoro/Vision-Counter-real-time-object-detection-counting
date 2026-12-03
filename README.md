# Vision Counter – real-time object detection & counting

Detects, tracks and counts **people, cars or products** in a live camera feed or a video file
and shows the results in a lightweight web dashboard.

**Stack:** Python · OpenCV · Ultralytics YOLO (YOLO11) + ByteTrack · Flask · vanilla JS (no CDN, works offline)

![Dashboard](docs/dashboard.png)

## What it does

- **Detection + tracking** – YOLO finds objects in each frame, ByteTrack gives each one a stable ID across frames.
- **Counting**
  - *in frame now* – how many objects of each class are visible right now (+ peak),
  - *line crossings* – objects whose center crosses a virtual line, split into **in / out / net**
    (e.g. people entering a shop, cars passing a gate, products on a conveyor).
- **Dashboard** at `http://localhost:8000`
  - live annotated video (MJPEG stream),
  - KPI tiles, crossing table, event log,
  - time-series chart of objects in frame,
  - **CSV export** of the time series and every crossing event, **reset** button.
- **Any video source** – webcam (`0`), video file, RTSP/HTTP IP camera.
- **Fallback detector** – `--detector motion` uses plain OpenCV background subtraction, no neural network needed.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python app.py --source 0                     # webcam, counts person + car
```

The YOLO weights (`yolo11n.pt`, ~6 MB) download automatically on first run.

### Examples

```bash
# traffic video: count vehicles crossing a horizontal line at 60 % of the height, loop the video
python app.py --source traffic.mp4 --classes car truck bus motorcycle --line 0,0.6,1,0.6 --loop

# shop entrance from an IP camera: vertical line in the middle
python app.py --source rtsp://user:pass@192.168.1.20/stream --classes person --line 0.5,0,0.5,1

# products on a table / shelf (COCO classes like bottle, cup, cell phone, book ...)
python app.py --source 0 --classes bottle cup --line none

# bigger, more accurate model on an NVIDIA GPU
python app.py --source video.mp4 --model yolo11s.pt --device 0

# no YOLO at all – synthetic demo video + motion detector
python tools/make_demo_video.py demo.mp4
python app.py --source demo.mp4 --detector motion --loop
```

### Options

| Option | Default | Meaning |
|---|---|---|
| `--source` | `0` | webcam index, video file, or RTSP/HTTP URL |
| `--detector` | `yolo` | `yolo` or `motion` |
| `--model` | `yolo11n.pt` | YOLO weights (`yolo11s.pt`, `yolov8n.pt`, or your own `best.pt`) |
| `--classes` | `person car` | class names to keep; pass `--classes` with nothing after it for all 80 COCO classes |
| `--conf` | `0.35` | confidence threshold |
| `--line` | `0,0.55,1,0.55` | counting line `x1,y1,x2,y2` as fractions of the frame, or `none` |
| `--device` | auto | `cpu`, `0` (CUDA), `mps` (Apple Silicon) |
| `--loop` | off | replay a video file forever |
| `--host` / `--port` | `127.0.0.1` / `8000` | use `--host 0.0.0.0` to open the dashboard from another device |

**Line direction:** for a line drawn from (x1,y1) to (x2,y2), crossing from its left-hand side to
its right-hand side is **in**. For the default horizontal line that means *top → bottom = in*.

## Counting custom products

The pretrained model knows the 80 [COCO classes](https://docs.ultralytics.com/datasets/detect/coco/).
For specific products (your own packaging, defects, parts on a line) train a custom model:

1. Collect ~100–300 images per class, label them (e.g. Roboflow, CVAT, Label Studio) in YOLO format.
2. `yolo detect train data=data.yaml model=yolo11n.pt epochs=100 imgsz=640`
3. `python app.py --model runs/detect/train/weights/best.pt --classes my_product`

## API

| Endpoint | Description |
|---|---|
| `GET /` | dashboard |
| `GET /video_feed` | MJPEG stream of the annotated video |
| `GET /api/stats` | current counts, peaks, in/out totals, last events, FPS, status |
| `GET /api/history` | per-second history of objects in frame (last 15 min) |
| `POST /api/reset` | reset counters |
| `GET /export.csv` | CSV export |

## Project structure

```
app.py                 Flask server + CLI
vision/
  detectors.py         YoloDetector (YOLO + ByteTrack), MotionDetector (OpenCV) + centroid tracker
  counter.py           LineCounter + per-class counting (pure Python, unit-tested)
  pipeline.py          background thread: capture → detect → count → annotate → stats
  types.py             Detection, CrossingEvent
templates/, static/    dashboard (HTML, CSS, JS canvas chart)
tests/                 pytest unit tests for the counting logic
tools/                 synthetic demo video generator
```

## Tests

```bash
pip install pytest
python -m pytest -q
```

## Possible extensions

- several lines / polygon zones (e.g. queue length in a zone, dwell time),
- persisting counts to SQLite/PostgreSQL and daily reports,
- alerts (zone over capacity → webhook / e-mail),
- multiple cameras in one dashboard,
- Docker image and ONNX/TensorRT export for edge devices (Jetson, Raspberry Pi + Hailo).
