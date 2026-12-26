"""Resolution enhancement: target sizes, Real-ESRGAN upscaling and GFPGAN loading (no DB)."""

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from app.config import get_settings
from app.services import enhance

MODELS = get_settings().models_dir
needs_upscaler = pytest.mark.skipif(not enhance.models_present(MODELS), reason="upscaler weights not downloaded")
needs_faces = pytest.mark.skipif(not enhance.models_present(MODELS, faces=True), reason="face models not downloaded")


def test_target_sizes():
    assert enhance.target_size(854, 480, "1080p") == (1920, 1080)  # snapped to the standard frame
    assert enhance.target_size(640, 360, "720p") == (1280, 720)
    assert enhance.target_size(1280, 720, "1080p") == (1920, 1080)
    assert enhance.target_size(720, 1280, "1080p") == (1080, 1920)  # vertical video: short side
    assert enhance.target_size(1000, 1000, "720p") is None  # already that large: no upscale
    assert enhance.target_size(1920, 1080, "720p") is None
    assert enhance.target_size(640, 360, "original") is None
    assert enhance.target_size(640, 480, "720p") == (960, 720)  # 4:3 keeps its aspect ratio


def _scene(h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(3)
    ys, xs = np.mgrid[0:h, 0:w]
    img = np.stack([120 + 80 * np.sin(xs / 37), 90 + 60 * np.cos(ys / 23), 140 + 50 * np.sin((xs + ys) / 51)], -1)
    for _ in range(25):  # hard-edged shapes
        y, x, s = rng.integers(0, h - 40), rng.integers(0, w - 40), rng.integers(10, 40)
        img[y : y + s, x : x + s] = rng.integers(0, 255, 3)
    return np.clip(img, 0, 255).astype(np.uint8)


def _grad(img: np.ndarray) -> np.ndarray:
    g = img.astype(np.float32).mean(-1)
    return np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))


@needs_upscaler
@pytest.mark.parametrize("variant", ["fast", "best"])
def test_upscaler_sharper_than_resize_and_faithful(variant):
    hi = _scene(720, 1280)
    lo = np.asarray(Image.fromarray(hi).resize((640, 360), Image.Resampling.BICUBIC))
    up = enhance.Upscaler.get(MODELS).upscale(lo, 1280, 720, detail=0.5, variant=variant)
    assert up.shape == (720, 1280, 3) and up.dtype == np.uint8
    naive = np.asarray(Image.fromarray(lo).resize((1280, 720), Image.Resampling.BICUBIC))
    # edge contrast on the true edges: rebuilt to ~the original, where plain resizing loses a third
    edges = _grad(hi) > 100
    g_hi, g_up, g_naive = (float(_grad(a)[edges].mean()) for a in (hi, up, naive))
    if variant == "best":
        assert g_up > 1.3 * g_naive
        assert 0.8 * g_hi < g_up < 1.25 * g_hi
    else:  # the light model is gentler on flat synthetic blocks (on real photos it matches the original's edges)
        assert 1.05 * g_naive < g_up < 1.25 * g_hi
    # ...without changing the picture: same colours and layout as the original at large scale
    blur = lambda a: ndimage.gaussian_filter(a.astype(np.float32), (4, 4, 0))  # noqa: E731
    assert np.abs(blur(up) - blur(hi)).mean() < 6


@needs_upscaler
def test_detail_strength_changes_output():
    lo = _scene(180, 320)
    u = enhance.Upscaler.get(MODELS)
    smooth, fine = u.upscale(lo, 640, 360, 0.0, "best"), u.upscale(lo, 640, 360, 1.0, "best")
    assert np.abs(smooth.astype(int) - fine.astype(int)).mean() > 0.3
    assert enhance.quantize_detail(0.45) == 0.5 and enhance.quantize_detail(0.0) == 0.2


@needs_upscaler
@pytest.mark.parametrize("variant", ["fast", "best"])
def test_tiled_matches_whole_frame(variant):
    """Frames are split into overlapping tiles (Neural Engine on a Mac); seams must not show,
    and the result must match the reference PyTorch model run on the whole frame."""
    import torch

    u = enhance.Upscaler.get(MODELS)
    lo = _scene(540, 960)
    tiled = u.upscale(lo, 1920, 1080, 0.5, variant).astype(np.float32)
    net = u._net(*u._key(variant, 0.5))
    with torch.inference_mode():
        x = torch.from_numpy(lo).permute(2, 0, 1)[None].float() / 255
        whole = torch.nn.functional.interpolate(net(x), size=(1080, 1920), mode="bicubic", antialias=True)
        whole = whole[0].clamp(0, 1).mul(255).round().permute(1, 2, 0).numpy()
    assert np.abs(tiled - whole).mean() < 1.0


@needs_faces
def test_gfpgan_weights_load_strictly():
    import torch

    from app.services.gfpgan_arch import GFPGANv1Clean

    sd = torch.load(MODELS / enhance.GFPGAN_FILE, map_location="cpu", weights_only=True)["params_ema"]
    GFPGANv1Clean().load_state_dict(sd, strict=True)


@needs_faces
def test_no_faces_leaves_upscale_untouched():
    lo = _scene(360, 640)
    up = enhance.Upscaler.get(MODELS).upscale(lo, 1280, 720)
    out = enhance.FaceRestorer.get(MODELS).restore(lo, up, enhance.FaceTrack())
    assert np.array_equal(out, up)


def test_small_face_mask_weights_by_size():
    """Small faces get full protection, it fades out by SMALL_FACE_MAX, and big faces are left alone."""
    boxes = np.array([[100, 100, 115, 118, 0.9],  # 15 px: fully protected
                      [300, 100, 334, 140, 0.9],  # 34 px: partly
                      [500, 100, 560, 170, 0.99]], np.float32)  # 60 px: untouched  # fmt: skip
    mask, (x0, y0, x1, y1) = enhance.small_face_mask(boxes, (720, 1280), 2.0, 2.0)
    at = lambda x, y: mask[int(y * 2) - y0, int(x * 2) - x0]  # noqa: E731  (source coords)
    assert at(107.5, 109) == pytest.approx(1.0)
    assert 0.3 < at(317, 120) < 0.7
    assert x1 <= 560 * 2  # the big face isn't even in the region
    assert at(107.5, 140) == 0  # soft edge ends a little outside the face
    assert enhance.small_face_mask(boxes[2:], (720, 1280), 2.0, 2.0) is None
    assert enhance.small_face_mask(boxes[:1], (720, 1280), 2.0, 2.0, skip_from=10) is None  # GFPGAN takes it


def test_small_face_guard_eases_sharpening_only_on_faces():
    class FakeDetector:
        calls = 0

        def detect(self, rgb, min_score):
            FakeDetector.calls += 1
            return np.array([[100, 100, 116, 118, 0.9, *([0] * 10)]], np.float32)

    src = _scene(360, 640)
    gentle = np.asarray(Image.fromarray(src).resize((1280, 720), Image.Resampling.BICUBIC)).astype(np.float32)
    up = np.clip(gentle + np.random.default_rng(0).normal(0, 30, gentle.shape), 0, 255).astype(np.uint8)  # "over-sharpened"
    guard = enhance.SmallFaceGuard(FakeDetector())
    try:
        outs = []
        for _ in range(4):
            guard.start(src)
            outs.append(guard.apply(src, up))
    finally:
        guard.close()
    assert FakeDetector.calls == 2  # frames 0 and 3; frames 1-2 reuse the boxes
    out = outs[1].astype(np.float32)
    face = (slice(210, 226), slice(208, 224))
    before, after = np.abs(up[face] - gentle[face]).mean(), np.abs(out[face] - gentle[face]).mean()
    assert after < 0.4 * before  # mostly the natural resize on the face...
    assert after > 0.1 * before  # ...keeping a little of the sharpening
    assert np.array_equal(outs[1][:150], up[:150]) and np.array_equal(outs[1][:, 400:], up[:, 400:])  # rest untouched
