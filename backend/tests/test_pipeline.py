"""Engine tests (no DB, no network): detection finds the mark and cleaning removes it."""

from pathlib import Path

import numpy as np
import pytest

from app.config import get_settings
from app.services import detect, inpaint, media
from app.services import imaging as im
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


@pytest.mark.skipif(not get_settings().lama_model_path.exists(), reason="LaMa model not downloaded")
def test_lama_fill_removes_mark(sample):
    info = media.probe(sample)
    mask = im.dilate(detect.detect(sample, info).mask, 3)
    frame = next(media.iter_frames(sample, W, H)).copy()
    alpha, _ = render_mark(W, H)
    cfg = get_settings()
    out = inpaint.LamaFiller.get(cfg.lama_model_path, cfg.lama_device).fill(frame, mask)
    assert out.shape == frame.shape and out.dtype == np.uint8
    core = alpha > 0.4
    # inside the strokes the white overlay brightened pixels; cleaned ones should be much darker
    assert out[core].mean() < frame[core].mean() - 40
    # and the unmasked area is essentially untouched
    outside = im.erode(np.where(mask == 0, 255, 0).astype(np.uint8), 8) > 0
    assert np.abs(out[outside].astype(int) - frame[outside].astype(int)).mean() < 6


def test_hybrid_compositor_uses_keyframe_texture():
    rng = np.random.default_rng(1)
    crop = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), np.uint8)
    mask[24:40, 20:44] = 255
    comp = inpaint.HybridInpainter((64, 64), inpaint.Box(10, 10, 54, 54), 12, temporal=True)
    with pytest.raises(inpaint.EngineUnavailable):
        comp.process(0, crop, mask)
    comp.add_keyframe(0, crop)
    comp.add_keyframe(10, crop)
    out = comp.process(5, crop, mask)
    far = im.erode(np.where(mask == 0, 255, 0).astype(np.uint8), 8) > 0  # beyond the feathered edge
    assert (out[far] == crop[far]).all()
    assert np.abs(out.astype(int) - crop.astype(int))[mask > 0].mean() < 30


def test_keyframe_plan():
    plan = keyframe_plan(0, 240, 24, "balanced", [[100, 130]], use_gemini=False)
    assert plan[0] == "balanced" and plan[239] == "balanced"
    assert plan[12] == "balanced"  # local LaMa: every 0.5 s
    assert all(plan[i] == "studio" for i in range(100, 131, 6))
    gem = keyframe_plan(0, 240, 24, "balanced", [], use_gemini=True)
    assert sorted(gem)[:2] == [0, 48]  # Gemini: every 2 s
    fast = keyframe_plan(0, 240, 24, "fast", [], use_gemini=True)
    assert sorted(fast)[:2] == [0, 24]  # Fast is always local, every 1 s


def test_context_box_stays_inside():
    box = inpaint.context_box((1180, 650, 90, 40), None, 1280, 720)
    assert 0 <= box.x0 < box.x1 <= 1280 and 0 <= box.y0 < box.y1 <= 720
    assert box.x0 <= 1180 and box.x1 >= 1270


def test_gemini_failure_falls_back_to_lama():
    from types import SimpleNamespace

    from app.services import pipeline

    class Failing:
        last_error = fatal_error = "Gemini quota is 0"

        def fill(self, crop, mask):
            return None

    class Local:
        device = SimpleNamespace(type="mps")
        calls = 0

        def fill(self, crop, mask):
            Local.calls += 1
            return crop

    crop = np.full((32, 32, 3), 128, np.uint8)
    mask = np.zeros((32, 32), np.uint8)
    mask[10:20, 10:20] = 255
    comp = inpaint.HybridInpainter((32, 32), inpaint.Box(0, 0, 32, 32), 8, temporal=False)
    stats = pipeline._KeyframeStats()
    plan = {0: "balanced", 5: "fast"}
    gem = {"balanced": Failing(), "studio": Failing()}
    pipeline._fill_keyframes([(0, crop), (5, crop)], plan, lambda i: mask, comp, Local(), gem, stats)
    assert Local.calls == 2 and stats.fallback == 1 and stats.gemini_ok == 0
    engine, warning = pipeline._describe_engine(stats, Local(), used_gemini=True)
    assert "fallback" in engine and "quota" in warning
    assert comp.keys == [0, 5]
