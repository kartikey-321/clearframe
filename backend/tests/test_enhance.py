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
def test_upscaler_sharper_than_resize_and_faithful():
    hi = _scene(720, 1280)
    lo = np.asarray(Image.fromarray(hi).resize((640, 360), Image.Resampling.BICUBIC))
    up = enhance.Upscaler.get(MODELS).upscale(lo, 1280, 720, detail=0.5)
    assert up.shape == (720, 1280, 3) and up.dtype == np.uint8
    naive = np.asarray(Image.fromarray(lo).resize((1280, 720), Image.Resampling.BICUBIC))
    # edge contrast on the true edges: rebuilt to ~the original, where plain resizing loses a third
    edges = _grad(hi) > 100
    g_hi, g_up, g_naive = (float(_grad(a)[edges].mean()) for a in (hi, up, naive))
    assert g_up > 1.3 * g_naive
    assert 0.8 * g_hi < g_up < 1.25 * g_hi
    # ...without changing the picture: same colours and layout as the original at large scale
    blur = lambda a: ndimage.gaussian_filter(a.astype(np.float32), (4, 4, 0))  # noqa: E731
    assert np.abs(blur(up) - blur(hi)).mean() < 6


@needs_upscaler
def test_detail_strength_changes_output():
    lo = _scene(180, 320)
    u = enhance.Upscaler.get(MODELS)
    smooth, fine = u.upscale(lo, 640, 360, 0.0), u.upscale(lo, 640, 360, 1.0)
    assert np.abs(smooth.astype(int) - fine.astype(int)).mean() > 0.3


@needs_upscaler
def test_tiled_matches_whole_frame():
    """Large frames are split into overlapping tiles; seams must not show."""
    import torch

    u = enhance.Upscaler.get(MODELS)
    lo = _scene(540, 960)  # > MAX_TILE_PX, so tiled
    tiled = u.upscale(lo, 1920, 1080, 0.5).astype(np.float32)
    with u._lock, torch.inference_mode():
        x = torch.from_numpy(lo).to(u.device).permute(2, 0, 1)[None].float() / 255
        whole = torch.nn.functional.interpolate(u.model(x), size=(1080, 1920), mode="bicubic", antialias=True)
        whole = whole[0].clamp(0, 1).mul(255).round().permute(1, 2, 0).cpu().numpy()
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
