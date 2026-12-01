"""Generate a synthetic clip with a semi-transparent 'Flow' mark in the bottom-right.

    uv run python -m tests.make_sample out.mp4 [--width 1280 --height 720 --seconds 4]
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np


def render_mark(width: int, height: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Alpha map (0..1) of a white 'Flow' wordmark + sparkle, and its bbox."""
    canvas = np.zeros((height, width), np.uint8)
    scale = height / 720 * 1.1
    thick = max(2, int(round(scale * 2.2)))
    (tw, th), base = cv2.getTextSize("Flow", cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    x = int(width - tw - width * 0.06)
    y = int(height - height * 0.06)
    cv2.putText(canvas, "Flow", (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, 255, thick, cv2.LINE_AA)
    cx, cy, r = x + tw + int(th * 0.8), y - th // 2, int(th * 0.45)
    pts = np.array([[cx, cy - r], [cx + r // 3, cy - r // 3], [cx + r, cy], [cx + r // 3, cy + r // 3],
                    [cx, cy + r], [cx - r // 3, cy + r // 3], [cx - r, cy], [cx - r // 3, cy - r // 3]], np.int32)  # fmt: skip
    cv2.fillPoly(canvas, [pts], 255, cv2.LINE_AA)
    return canvas.astype(np.float32) / 255.0 * 0.6, (x, y - th, cx + r - x, th + base)


def background(t: float, width: int, height: int, rng_tex: np.ndarray) -> np.ndarray:
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    shift = t * 60
    r = 90 + 60 * np.sin((xs + shift) / 210.0) + 30 * np.cos(ys / 160.0)
    g = 60 + 40 * np.sin((ys - shift * 0.5) / 180.0)
    b = 120 + 70 * np.cos((xs * 0.6 + ys * 0.4 + shift) / 260.0)
    img = np.stack([b, g, r], axis=-1)
    tex = np.roll(rng_tex, int(shift), axis=1)[:height, :width, None]
    return np.clip(img + tex, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--fps", type=int, default=24)
    a = ap.parse_args()

    alpha, _ = render_mark(a.width, a.height)
    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur(rng.normal(0, 18, (a.height, a.width * 2)).astype(np.float32), (0, 0), 2.5)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{a.width}x{a.height}",
           "-r", str(a.fps), "-i", "pipe:0", "-f", "lavfi", "-i", f"sine=frequency=440:duration={a.seconds}",
           "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(a.out)]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    a3 = alpha[..., None]
    for i in range(int(a.seconds * a.fps)):
        bg = background(i / a.fps, a.width, a.height, tex).astype(np.float32)
        frame = bg * (1 - a3) + 255 * a3
        proc.stdin.write(frame.astype(np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()


if __name__ == "__main__":
    main()
