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


@pytest.fixture(scope="module")
def icon_sample(tmp_path_factory) -> Path:
    import subprocess
    import sys

    out = tmp_path_factory.mktemp("media") / "icon.mp4"
    subprocess.run([sys.executable, "-m", "tests.make_sample", str(out), "--width", "1280", "--height", "720",
                    "--seconds", "2", "--icon"], check=True, cwd=Path(__file__).parent.parent)  # fmt: skip
    return out


def test_mask_covers_solid_icon_completely(icon_sample):
    """Regression: edge detection alone produced a hollow ring, leaving the icon's centre as a dot."""
    from tests.make_sample import render_icon

    info = media.probe(icon_sample)
    mask = detect.detect(icon_sample, info).mask
    alpha = render_icon(1280, 720)
    visible = alpha > 0.01
    covered = (mask[visible] > 0).mean()
    assert covered > 0.995, f"mask covers only {covered:.1%} of the icon"
    # and it doesn't balloon: at most ~3x the icon's own area
    assert (mask > 0).sum() < 3 * visible.sum()


@pytest.mark.skipif(not get_settings().lama_model_path.exists(), reason="LaMa model not downloaded")
def test_no_residual_dot_after_fill(icon_sample):
    """Cleaned pixels must match the true background: no ghost, outline or dot left behind."""
    from tests.make_sample import background, render_icon

    info = media.probe(icon_sample)
    mask = im.dilate(detect.detect(icon_sample, info).mask, 6)
    frame = next(media.iter_frames(icon_sample, 1280, 720)).copy()
    cfg = get_settings()
    out = inpaint.LamaFiller.get(cfg.lama_model_path, cfg.lama_device).fill(frame, mask)

    rng = np.random.default_rng(0)
    from scipy import ndimage

    tex = ndimage.gaussian_filter(rng.normal(0, 18, (720, 2560)).astype(np.float32), 2.5)
    truth = np.clip(background(0.0, 1280, 720, tex), 0, 255)
    icon = render_icon(1280, 720) > 0.01
    before = np.abs(frame[icon].astype(float) - truth[icon]).mean()
    err = np.abs(out[icon].astype(float) - truth[icon])
    # the mark itself was a ~50-level brightening; what's left must be at noise level
    assert before > 30
    assert err.mean() < 12 and np.percentile(err, 99) < 40, (err.mean(), np.percentile(err, 99))
    # no bright blob: the cleaned area is not systematically brighter than the truth
    assert (out[icon].astype(float) - truth[icon]).mean() < 6


# ---------------------------------------------------------------- Flow sparkle: exact removal
FW, FH = 1280, 720


@pytest.fixture(scope="module")
def flow_sample(tmp_path_factory) -> Path:
    import subprocess
    import sys

    out = tmp_path_factory.mktemp("media") / "flow.mp4"
    subprocess.run([sys.executable, "-m", "tests.make_sample", str(out), "--width", str(FW), "--height", str(FH),
                    "--seconds", "2", "--flow"], check=True, cwd=Path(__file__).parent.parent)  # fmt: skip
    return out


def test_flow_sparkle_detected_as_exact(flow_sample):
    from app.services import sparkle

    d = detect.detect(flow_sample, media.probe(flow_sample)).info
    assert d["method"] == "exact"
    assert d["confidence"] >= detect.REVIEW_CONFIDENCE
    s = sparkle.Sparkle.from_dict(d["sparkle"])
    ex, ey = sparkle.expected_center(FW, FH)
    assert abs(s.cx - ex) < 0.5 and abs(s.cy - ey) < 0.5
    assert abs(s.alpha - 0.3) < 0.03
    assert s.residual < 1.3


def test_flow_sparkle_removed_without_trace(flow_sample):
    """Cleaned pixels match the unmarked original: no ghost, outline or dots."""
    from app.services import sparkle
    from tests.make_sample import background, texture

    info = media.probe(flow_sample)
    s = sparkle.fit(flow_sample, info)
    x0, y0, x1, y1 = sparkle.bbox(s, FW, FH)
    cov = sparkle.sparkle_coverage((y1 - y0, x1 - x0), s, x0, y0)
    star = cov > 0.01
    tex = texture(FW, FH)
    for i, frame in enumerate(media.iter_frames(flow_sample, FW, FH, select_every=12)):
        truth = background(i * 12 / 24, FW, FH, tex)[y0:y1, x0:x1]
        marked = frame[y0:y1, x0:x1].astype(np.float32)
        cleaned = sparkle.remove(frame[y0:y1, x0:x1], cov, s.alpha).astype(np.float32)
        before = np.abs(marked - truth)[star].mean()
        after = np.abs(cleaned - truth)[star]
        # compression noise is ~1-2 levels; the mark itself is ~50
        assert before > 20
        assert after.mean() < 3.0, after.mean()
        assert np.percentile(after, 99) < 10


def test_other_marks_are_not_treated_as_the_sparkle(icon_sample, sample):
    """A differently-shaped star (or the wordmark) must fall back to the generic detector."""
    for clip in (icon_sample, sample):
        d = detect.detect(clip, media.probe(clip)).info
        assert d.get("method", "inpaint") != "exact"


def _shrunk_flow_clips(tmp: Path, w: int = 640, h: int = 360, crf: str = "23") -> tuple[Path, Path]:
    """A 720p Flow clip shrunk to (w, h) and re-encoded, the way 360p copies are made, plus the same without the mark."""
    import subprocess

    from tests.make_sample import background, render_flow_sparkle, texture

    alpha = render_flow_sparkle(FW, FH)[..., None]
    tex = texture(FW, FH)
    out = []
    for name, marked in (("marked", True), ("clean", False)):
        path = tmp / f"shrunk_{name}.mp4"
        p = subprocess.Popen([media.FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}", "-r", "24",
                              "-i", "-", "-vf", f"scale={w}:{h}:flags=bicubic", "-c:v", "libx264", "-crf", crf, "-pix_fmt", "yuv420p",
                              str(path)], stdin=subprocess.PIPE)  # fmt: skip
        for i in range(36):
            img = background(i / 24, FW, FH, tex)
            if marked:
                img = alpha * 255 + (1 - alpha) * img
            p.stdin.write(np.clip(np.rint(img), 0, 255).astype(np.uint8).tobytes())
        p.stdin.close()
        assert p.wait() == 0
        out.append(path)
    return out[0], out[1]


def test_shrunk_360p_sparkle_removed_exactly_and_keeps_texture(tmp_path):
    """360p copies of Flow clips: the small star is still recognised (no fallback to AI fill), and
    removing it leaves no outline behind."""
    from app.services import sparkle

    marked, clean = _shrunk_flow_clips(tmp_path)
    info = media.probe(marked)
    d = detect.detect(marked, info).info
    assert d["method"] == "exact"
    s = sparkle.Sparkle.from_dict(d["sparkle"])
    assert sparkle.is_shrunk(s) and abs(s.alpha - sparkle.FLOW_ALPHA) < 0.01
    assert s.alpha * sparkle.CHROMA_MIN <= s.chroma_alpha <= s.alpha

    W, H = info.width, info.height
    x0, y0, x1, y1 = sparkle.bbox(s, W, H)
    cov = sparkle.sparkle_coverage((y1 - y0, x1 - x0), s, x0, y0)
    ccov = sparkle.chroma_coverage(cov, s.chroma_blur)
    star = cov > 0.02
    mean_err, p99 = [], []
    for a, b in zip(media.iter_frames(marked, W, H), media.iter_frames(clean, W, H)):
        truth = b[y0:y1, x0:x1].astype(np.float32)
        err = np.abs(sparkle.remove(a[y0:y1, x0:x1], cov, s.alpha, None, s.chroma_alpha, ccov).astype(np.float32) - truth)[star]
        mean_err.append(err.mean())
        p99.append(np.percentile(err, 99))
    # the mark itself is ~40 levels; two encodes of the same clean video already differ by ~1.5
    assert np.mean(mean_err) < 3.0, np.mean(mean_err)
    assert np.mean(p99) < 12, np.mean(p99)


def test_edge_cleanup_keeps_texture():
    """The hairline clean-up touches only the star's partly covered edge pixels, and keeps texture there."""
    from scipy import ndimage

    from app.services import sparkle

    for r in (11.97, 23.94):  # 360p and 720p stars
        cov = sparkle.coverage((120, 120), 60, 60, r)
        star = cov > 0.01
        assert (sparkle.seam(cov) > 0).sum() < 0.4 * star.sum()  # was 82% (360p) and 47% (720p)
    rng = np.random.default_rng(1)
    scene = np.clip(ndimage.gaussian_filter(rng.normal(120, 40, (120, 120, 3)), (0.7, 0.7, 0)), 0, 255).astype(np.float32)
    cov = sparkle.coverage((120, 120), 60, 60, 23.94)
    marked = np.clip(np.rint(0.3 * cov[..., None] * 255 + (1 - 0.3 * cov[..., None]) * scene), 0, 255).astype(np.uint8)
    out = sparkle.remove(marked, cov, 0.3).astype(np.float32)
    grad = lambda g: np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))[cov > 0.01].mean()  # noqa: E731
    assert grad(out.mean(-1)) > 0.88 * grad(scene.mean(-1))  # wide-band smoothing kept only 80%
