"""Generate a synthetic clip with a semi-transparent 'Flow' mark in the bottom-right.

    uv run python -m tests.make_sample out.mp4 [--width 1280 --height 720 --seconds 4]
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

SS = 4  # supersampling for anti-aliased text


def render_icon(width: int, height: int, opacity: float = 0.3) -> np.ndarray:
    """Alpha map of a solid four-point sparkle in the bottom-right (like the real Flow/Veo mark)."""
    canvas = Image.new("L", (width * SS, height * SS), 0)
    draw = ImageDraw.Draw(canvas)
    r = height * 0.04 * SS
    cx, cy = width * SS * 0.905, height * SS * 0.83
    pts = []
    for k in range(64):  # concave four-point star (astroid-like)
        t = 2 * np.pi * k / 64
        pts.append((cx + r * np.cos(t) ** 3, cy + r * np.sin(t) ** 3))
    draw.polygon(pts, fill=255)
    small = canvas.resize((width, height), Image.Resampling.BOX)
    return np.asarray(small, np.float32) / 255.0 * opacity


def render_mark(width: int, height: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Alpha map (0..0.6) of a white 'Flow' wordmark + sparkle, and its bbox (x, y, w, h)."""
    font = ImageFont.load_default(size=int(height * 0.045 * SS))
    canvas = Image.new("L", (width * SS, height * SS), 0)
    draw = ImageDraw.Draw(canvas)
    l, t, r, b = draw.textbbox((0, 0), "Flow", font=font, stroke_width=SS)
    tw, th = r - l, b - t
    x = int(width * SS - tw - th * 1.6 - width * SS * 0.04)
    y = int(height * SS * 0.94 - th)
    draw.text((x - l, y - t), "Flow", fill=255, font=font, stroke_width=SS, stroke_fill=255)
    cx, cy, rr = x + tw + th * 0.8, y + th / 2, th * 0.5
    q = rr / 3
    draw.polygon([(cx, cy - rr), (cx + q, cy - q), (cx + rr, cy), (cx + q, cy + q),
                  (cx, cy + rr), (cx - q, cy + q), (cx - rr, cy), (cx - q, cy - q)], fill=255)  # fmt: skip
    small = canvas.resize((width, height), Image.Resampling.BOX)
    alpha = np.asarray(small, np.float32) / 255.0 * 0.6
    bbox = (x // SS, y // SS, int((cx + rr - x) / SS) + 1, th // SS + 1)
    return alpha, bbox


def render_flow_sparkle(width: int, height: int, opacity: float = 0.3) -> np.ndarray:
    """Alpha map of the real Flow/Veo sparkle (the measured template) at its usual spot."""
    from app.services import sparkle

    t = sparkle.template()
    cx, cy = sparkle.expected_center(width, height)
    r = t.r * min(width, height) / t.ref_short_side
    return sparkle.coverage((height, width), cx, cy, r) * opacity


def texture(width: int, height: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return ndimage.gaussian_filter(rng.normal(0, 18, (height, width * 2)).astype(np.float32), 2.5)


def background(t: float, width: int, height: int, tex: np.ndarray) -> np.ndarray:
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    shift = t * 60
    r = 90 + 60 * np.sin((xs + shift) / 210.0) + 30 * np.cos(ys / 160.0)
    g = 60 + 40 * np.sin((ys - shift * 0.5) / 180.0)
    b = 120 + 70 * np.cos((xs * 0.6 + ys * 0.4 + shift) / 260.0)
    img = np.stack([r, g, b], axis=-1)
    img += np.roll(tex, int(shift), axis=1)[:height, :width, None]
    return np.clip(img, 0, 255)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--icon", action="store_true", help="solid astroid sparkle only (no wordmark)")
    ap.add_argument("--flow", action="store_true", help="the real Flow/Veo sparkle (measured shape)")
    a = ap.parse_args()

    if a.flow:
        alpha = render_flow_sparkle(a.width, a.height)
    elif a.icon:
        alpha = render_icon(a.width, a.height)
    else:
        alpha = render_mark(a.width, a.height)[0]
    tex = texture(a.width, a.height)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.width}x{a.height}",
           "-r", str(a.fps), "-i", "pipe:0", "-f", "lavfi", "-i", f"sine=frequency=440:duration={a.seconds}",
           "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(a.out)]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    a3 = alpha[..., None]
    for i in range(int(a.seconds * a.fps)):
        frame = background(i / a.fps, a.width, a.height, tex) * (1 - a3) + 255 * a3
        proc.stdin.write(frame.astype(np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()


if __name__ == "__main__":
    main()
