"""Generate a synthetic test video (moving blobs crossing the middle line).

    python tools/make_demo_video.py demo.mp4

Useful to try the dashboard with --detector motion without any camera or real footage.
"""
import sys

import cv2
import numpy as np

W, H, FPS, SECONDS = 960, 540, 25, 20


def main(path: str) -> None:
    rng = np.random.default_rng(42)
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    # (x, start_frame, speed px/frame, w, h, colour); positive speed moves down
    objects = [
        (int(rng.integers(60, W - 120)), int(rng.integers(0, FPS * (SECONDS - 6))),
         float(rng.choice([-1, 1]) * rng.uniform(3, 6)), int(rng.integers(40, 80)), int(rng.integers(60, 110)),
         tuple(int(c) for c in rng.integers(60, 255, 3)))
        for _ in range(14)
    ]
    background = np.full((H, W, 3), 40, np.uint8)
    cv2.rectangle(background, (0, 0), (W, H), (52, 52, 52), 40)
    for f in range(FPS * SECONDS):
        frame = background.copy()
        for x, start, v, w, h, col in objects:
            if f < start:
                continue
            y = -h + (f - start) * v if v > 0 else H + (f - start) * v
            if -h < y < H:
                cv2.rectangle(frame, (x, int(y)), (x + w, int(y) + h), col, -1)
        out.write(frame)
    out.release()
    print(f"wrote {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "demo.mp4")
