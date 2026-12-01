"""Engine tests (no DB, no network): detection finds the mark and cleaning removes it."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.services import detect, inpaint, media
from app.services.pipeline import keyframe_plan
from tests.make_sample import render_mark

W, H, SECONDS = 640, 360, 3


@pytest.fixture(scope="module")
def sample(tmp_path_factory) -> Path:
    import subprocess
    import sys

    out = tmp_path_factory.mktemp("media") / "sample.mp4"
    subprocess.run([sys.executable, "-m", "tests.make_sample", str(out), "--width", str(W), "--height", str(H),
                    "--seconds", str(SECONDS)], check=True, cwd=Path(__file__).parent.parent)  # fmt: skip
    return out


def test_probe(sample):
    info = media.probe(sample)
    assert (info.width, info.height) == (W, H)
    assert info.has_audio and info.frame_count == SECONDS * 24


def test_detects_bottom_right_mark(sample):
    info = media.probe(sample)
    result = detect.detect(sample, info)
    d = result.info
    _, (tx, ty, tw, th) = render_mark(W, H)
    bx, by, bw, bh = d["bbox"]
    assert d["position"] == "Bottom-right"
    assert d["motion"] == "Static"
    assert d["confidence"] >= detect.REVIEW_CONFIDENCE
    assert d["found_frames"] >= 0.9 * d["total_frames"]
    # detected box overlaps the true mark well
    ix = max(0, min(bx + bw, tx + tw) - max(bx, tx))
    iy = max(0, min(by + bh, ty + th) - max(by, ty))
    assert ix * iy / (tw * th) > 0.7
    assert 0.3 < d["opacity"] <= 0.9


def test_opencv_fill_removes_mark(sample):
    info = media.probe(sample)
    mask = detect.detect(sample, info).mask
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    frame = next(media.iter_frames(sample, W, H)).copy()
    alpha, _ = render_mark(W, H)
    out = inpaint.opencv_fill(frame, mask)
    core = alpha > 0.4
    # inside the strokes, white overlay brightened pixels; cleaned ones should be much darker
    assert out[core].mean() < frame[core].mean() - 40


def test_keyframe_plan():
    plan = keyframe_plan(0, 240, 24, "balanced", [[100, 130]], gemini=True)
    assert plan[0] == "balanced" and plan[239] == "balanced"
    assert all(plan[i] == "studio" for i in range(100, 131, 18))
    assert keyframe_plan(0, 240, 24, "balanced", [], gemini=False) == {}
    assert keyframe_plan(0, 240, 24, "fast", [], gemini=True) == {}


def test_context_box_stays_inside():
    box = inpaint.context_box((1180, 650, 90, 40), None, 1280, 720)
    assert 0 <= box.x0 < box.x1 <= 1280 and 0 <= box.y0 < box.y1 <= 720
    assert box.x0 <= 1180 and box.x1 >= 1270
