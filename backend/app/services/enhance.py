"""AI resolution enhancement: upscale cleaned frames to 720p / 1080p, optionally restoring faces.

* Upscaler: Real-ESRGAN "realesr-general-x4v3" (SRVGGNetCompact, BSD-3-Clause), a small
  model for real-world video, run on the Apple Neural Engine via Core ML (PyTorch fallback). "Detail strength" blends it with its weak-denoise twin
  (realesr-general-wdn-x4v3) the same way Real-ESRGAN's own `-dn` option does:
  low = smoother / cleaner, high = keeps more fine texture and grain.
  It upscales 4x, then we resample to the exact target size (antialiased bicubic on the GPU).
* Face restoration (optional): RetinaFace (facexlib) finds faces in the cleaned source frame,
  GFPGAN v1.4 restores each aligned 512x512 face, and it is blended back into the upscaled frame.
  OpenCV is used only here, for face alignment / paste-back. Landmarks are steadied across
  frames and GFPGAN's noise is fixed, so restored faces don't shimmer.

The watermark remover is not involved: this runs on frames after they have been cleaned.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

RESOLUTIONS = {"720p": 720, "1080p": 1080}  # target short side
UPSCALER_FILES = ("realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth")  # "best" (+ detail blend)
FAST_FILE = "realesr-animevideov3.pth"  # "fast": Real-ESRGAN's lighter video model
GFPGAN_FILE = "GFPGANv1.4.pth"
DETECTOR_FILE = "detection_Resnet50_Final.pth"
MAX_TILE_PX = 420_000  # whole 480p frames run fastest; bigger ones are split (720p whole thrashes an 8 GB Mac)
TILE_OVERLAP = 12
MIN_FACE_PX = 24  # faces smaller than this (in the source) are left to the upscaler
DETECT_MAX_SIDE = 640  # face detection runs on a copy at most this large
MAX_FACES = 6

# Small faces: a GAN upscaler can't rebuild a face only ~10-40 px tall, so it invents hard eyes, brows and mouths
# (they look distorted). Over such faces the output is blended back toward a plain bicubic resize, softly.
SMALL_FACE_FULL = 20  # faces up to this size (shorter box side, source px) get full protection...
SMALL_FACE_MAX = 48  # ...fading to none at this size, where the upscaler (or GFPGAN) does well
SMALL_FACE_KEEP = 0.25  # share of the upscaler's sharpening kept on a protected face
SMALL_FACE_SCORE = 0.6  # detector confidence for small faces (they score lower than big ones)
SMALL_FACE_EVERY = 3  # detect on every 3rd frame and reuse the boxes in between (faces move little in 3 frames)

# FFHQ 5-point template for 512x512 aligned faces (eyes, nose, mouth corners), as used by GFPGAN
FACE_TEMPLATE = np.array(
    [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935], [201.26117, 371.41043], [313.08905, 371.15118]],
    np.float32,
)


class EnhanceUnavailable(RuntimeError):
    pass


def target_size(width: int, height: int, resolution: str | None) -> tuple[int, int] | None:
    """Output (w, h) for '720p' / '1080p' keeping the aspect ratio, or None if it wouldn't be an upscale."""
    short = RESOLUTIONS.get(resolution or "")
    if not short or min(width, height) >= short:
        return None
    s = short / min(width, height)
    w, h = int(round(width * s / 2) * 2), int(round(height * s / 2) * 2)
    # near-16:9 sources (e.g. 854x480) land on the standard frame size, not 1922x1080
    long_std = short * 16 // 9
    if w > h and abs(w - long_std) <= 0.005 * long_std:
        w = long_std
    elif h > w and abs(h - long_std) <= 0.005 * long_std:
        h = long_std
    return w, h


def models_present(model_dir: Path, faces: bool = False) -> bool:
    names = [*UPSCALER_FILES, FAST_FILE] + ([GFPGAN_FILE, DETECTOR_FILE] if faces else [])
    return all((model_dir / n).exists() for n in names)


def _device(pref: str):
    import torch

    if pref == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(pref)


def _load_state(path: Path) -> dict:
    import torch

    if not path.exists():
        raise EnhanceUnavailable(f"Model not found at {path}. Run scripts/download_models.sh")
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    for key in ("params_ema", "params"):
        if key in sd:
            return sd[key]
    return sd


# --------------------------------------------------------------------------- upscaler
def _srvgg(num_feat: int = 64, num_conv: int = 32, upscale: int = 4):
    import torch.nn.functional as F
    from torch import nn

    class SRVGGNetCompact(nn.Module):
        """Real-ESRGAN's compact VGG-style SR network (parameter names match the release)."""

        def __init__(self):
            super().__init__()
            self.upscale = upscale
            body: list[nn.Module] = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
            for _ in range(num_conv):
                body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
            body.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
            self.body = nn.ModuleList(body)
            self.upsampler = nn.PixelShuffle(upscale)

        def forward(self, x):
            out = x
            for layer in self.body:
                out = layer(out)
            return self.upsampler(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")

    return SRVGGNetCompact()


DETAIL_LEVELS = (0.2, 0.5, 0.8)  # Low / Medium / High for the "best" upscaler
CORE_TILE = 320  # target tile side in input px; ~100k-px tiles are the Neural Engine's sweet spot
COREML_REV = 2  # bump when the exported graph changes, so cached models are rebuilt

# Upscaler variants. "fast" is Real-ESRGAN's lighter video model (16 conv layers, ~2x faster);
# "best" is the general real-world model (32 layers) with the Detail-strength blend.
VARIANTS = {
    "fast": {"num_conv": 16, "files": (FAST_FILE,)},
    "best": {"num_conv": 32, "files": UPSCALER_FILES},
}


def quantize_detail(detail: float) -> float:
    return min(DETAIL_LEVELS, key=lambda level: abs(level - float(detail)))


def _coreml_supported() -> bool:
    import platform

    if platform.system() != "Darwin":
        return False
    try:
        import coremltools  # noqa: F401
    except Exception:
        return False
    return True


def _ceil8(v: int) -> int:
    return (v + 7) // 8 * 8


@dataclass(frozen=True)
class _TilePlan:
    rows: int
    cols: int
    core_h: int  # input rows each tile contributes
    core_w: int
    tile_h: int  # tile shape fed to the model (core + overlap, rounded up to a multiple of 8)
    tile_w: int


def _tile_plan(h: int, w: int) -> _TilePlan:
    rows, cols = max(1, int(np.ceil(h / CORE_TILE))), max(1, int(np.ceil(w / CORE_TILE)))
    core_h, core_w = int(np.ceil(h / rows)), int(np.ceil(w / cols))
    return _TilePlan(rows, cols, core_h, core_w, _ceil8(core_h + 2 * TILE_OVERLAP), _ceil8(core_w + 2 * TILE_OVERLAP))


class Upscaler:
    """Shared, lazily loaded, thread-safe Real-ESRGAN compact upscaler ("fast" or "best").

    On a Mac it runs on the Neural Engine through Core ML (~3x faster than the GPU via
    PyTorch; same weights, fp16). Core ML needs fixed input shapes, so each video is cut
    into equal overlapping tiles and a model is compiled once per (variant, detail, tile
    shape) and cached in models/coreml/. If Core ML fails, it falls back to PyTorch.
    """

    _instances: dict[tuple[str, str], "Upscaler"] = {}
    _create_lock = threading.Lock()

    def __init__(self, model_dir: Path, device: str, backend: str = "auto"):
        import torch

        self.torch = torch
        self.device = _device(device)
        self._weights = {name: _load_state(model_dir / name) for v in VARIANTS.values() for name in v["files"]}
        self._torch_models: dict[tuple[str, float], object] = {}
        self._lock = threading.Lock()
        self.cache_dir = model_dir / "coreml"
        self.use_coreml = backend != "torch" and _coreml_supported()
        self._ml: dict[tuple, tuple] = {}
        log.info("Real-ESRGAN ready (%s)", "Core ML / Neural Engine" if self.use_coreml else self.device)

    @classmethod
    def get(cls, model_dir: Path, device: str = "auto", backend: str = "auto") -> "Upscaler":
        key = (str(model_dir), f"{_device(device)}|{backend}")
        with cls._create_lock:
            if key not in cls._instances:
                cls._instances[key] = cls(model_dir, device, backend)
            return cls._instances[key]

    @property
    def backend_label(self) -> str:
        return "Neural Engine" if self.use_coreml else self.device.type.upper()

    def _state(self, variant: str, detail: float) -> dict:
        files = VARIANTS[variant]["files"]
        if len(files) == 1:
            return self._weights[files[0]]
        sharp, fine = self._weights[files[0]], self._weights[files[1]]
        return {k: (1 - detail) * sharp[k] + detail * fine[k] for k in sharp}

    def _net(self, variant: str, detail: float):
        m = _srvgg(num_conv=VARIANTS[variant]["num_conv"]).eval()
        m.load_state_dict(self._state(variant, detail), strict=True)
        return m

    @staticmethod
    def _key(variant: str, detail: float) -> tuple[str, float]:
        variant = variant if variant in VARIANTS else "fast"
        return variant, (quantize_detail(detail) if variant == "best" else 0.0)

    # ---------------------------------------------------------------- Core ML
    def needs_compile(self, h: int, w: int, variant: str, detail: float) -> bool:
        if not self.use_coreml:
            return False
        plan = _tile_plan(h, w)
        return not self._ml_path(*self._key(variant, detail), plan.tile_h, plan.tile_w).exists()

    def _ml_path(self, variant: str, detail: float, th: int, tw: int) -> Path:
        return self.cache_dir / f"realesrgan-{variant}-r{COREML_REV}_d{round(detail * 100):03d}_{th}x{tw}.mlpackage"

    def _coreml_model(self, variant: str, detail: float, th: int, tw: int):
        import shutil

        import coremltools as ct

        key = (variant, detail, th, tw)
        if key in self._ml:
            return self._ml[key]
        path = self._ml_path(*key)
        if not path.exists():
            log.info("compiling Real-ESRGAN (%s, detail %.2f) for Core ML, tile %dx%d", variant, detail, th, tw)
            torch = self.torch
            net = self._net(variant, detail)

            class ToImage(torch.nn.Module):
                """Model + 0..255 scaling + HWC layout, so the output is nearly a uint8 image."""

                def __init__(self, m):
                    super().__init__()
                    self.m = m

                def forward(self, x):
                    return (self.m(x) * 255.0 + 0.5).clamp(0.0, 255.0).permute(0, 2, 3, 1)

            with torch.inference_mode():
                traced = torch.jit.trace(ToImage(net).eval(), torch.rand(1, 3, th, tw))
            ml = ct.convert(traced, inputs=[ct.TensorType(name="x", shape=(1, 3, th, tw))],
                            outputs=[ct.TensorType(name="y", dtype=np.float16)],
                            compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS13)  # fmt: skip
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".tmp_{path.name}")
            shutil.rmtree(tmp, ignore_errors=True)
            ml.save(str(tmp))
            tmp.rename(path)
        model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        self._ml[key] = (model, "y")
        return self._ml[key]

    def _upscale_coreml(self, frame: np.ndarray, out_w: int, out_h: int, variant: str, detail: float) -> np.ndarray:
        """Tiles on the Neural Engine -> 4x uint8 frame -> area resize to (out_h, out_w, 3)."""
        import cv2

        h, w = frame.shape[:2]
        plan = _tile_plan(h, w)
        model, out_name = self._coreml_model(variant, detail, plan.tile_h, plan.tile_w)
        x = np.ascontiguousarray(frame.transpose(2, 0, 1), dtype=np.float32) * (1 / 255.0)
        ov = TILE_OVERLAP
        pad_b = (plan.rows - 1) * plan.core_h + plan.tile_h - ov - h
        pad_r = (plan.cols - 1) * plan.core_w + plan.tile_w - ov - w
        mode = "reflect" if min(h, w) > max(ov, pad_b, pad_r) else "edge"
        xp = np.pad(x, ((0, 0), (ov, max(0, pad_b)), (ov, max(0, pad_r))), mode=mode)
        big = np.empty((h * 4, w * 4, 3), np.uint8)
        for r in range(plan.rows):
            for c in range(plan.cols):
                y0, x0 = r * plan.core_h, c * plan.core_w
                if y0 >= h or x0 >= w:
                    continue
                pred = model.predict({"x": xp[None, :, y0 : y0 + plan.tile_h, x0 : x0 + plan.tile_w]})[out_name][0]
                ch, cw = min(plan.core_h, h - y0), min(plan.core_w, w - x0)
                big[y0 * 4 : (y0 + ch) * 4, x0 * 4 : (x0 + cw) * 4] = pred[ov * 4 : (ov + ch) * 4, ov * 4 : (ov + cw) * 4]
        if (out_w, out_h) == (w * 4, h * 4):
            return big
        return cv2.resize(big, (out_w, out_h), interpolation=cv2.INTER_AREA)

    def prepare(self, h: int, w: int, variant: str, detail: float) -> None:
        """Compile (first time only) and warm up the model for (h, w) frames, so the frame loop runs at full speed."""
        variant, detail = self._key(variant, detail)
        if not self.use_coreml:
            return
        with self._lock:
            try:
                plan = _tile_plan(h, w)
                model, out_name = self._coreml_model(variant, detail, plan.tile_h, plan.tile_w)
                model.predict({"x": np.zeros((1, 3, plan.tile_h, plan.tile_w), np.float32)})
            except Exception:
                log.exception("Core ML upscaler unavailable; using PyTorch")
                self.use_coreml = False

    # ---------------------------------------------------------------- PyTorch fallback
    def _run_tiled(self, model, x):
        """4x upscale of (1, 3, H, W) in overlapping tiles."""
        torch = self.torch
        _, _, h, w = x.shape
        if h * w <= MAX_TILE_PX:
            return model(x)
        s = 4
        n = int(np.ceil(np.sqrt(h * w / MAX_TILE_PX)))  # n x n grid
        th, tw = int(np.ceil(h / n)), int(np.ceil(w / n))
        out = torch.empty((1, 3, h * s, w * s), device=x.device, dtype=x.dtype)
        for y0 in range(0, h, th):
            for x0 in range(0, w, tw):
                y1, x1 = min(h, y0 + th), min(w, x0 + tw)
                py0, px0 = max(0, y0 - TILE_OVERLAP), max(0, x0 - TILE_OVERLAP)
                py1, px1 = min(h, y1 + TILE_OVERLAP), min(w, x1 + TILE_OVERLAP)
                tile = model(x[:, :, py0:py1, px0:px1])
                oy, ox = (y0 - py0) * s, (x0 - px0) * s
                out[:, :, y0 * s : y1 * s, x0 * s : x1 * s] = tile[:, :, oy : oy + (y1 - y0) * s, ox : ox + (x1 - x0) * s]
        return out

    def _torch_model(self, variant: str, detail: float):
        key = (variant, detail)
        if key not in self._torch_models:
            self._torch_models = {key: self._net(variant, detail).to(self.device)}  # keep one resident
        return self._torch_models[key]

    def upscale(self, frame: np.ndarray, out_w: int, out_h: int, detail: float = 0.5, variant: str = "fast") -> np.ndarray:
        """RGB uint8 (H, W, 3) -> RGB uint8 (out_h, out_w, 3)."""
        torch = self.torch
        import torch.nn.functional as F

        variant, detail = self._key(variant, detail)
        with self._lock, torch.inference_mode():
            if self.use_coreml:
                try:
                    return self._upscale_coreml(frame, out_w, out_h, variant, detail)
                except Exception:
                    log.exception("Core ML upscaling failed; falling back to PyTorch")
                    self.use_coreml = False
            model = self._torch_model(variant, detail)
            x = torch.from_numpy(np.ascontiguousarray(frame)).to(self.device).permute(2, 0, 1)[None].float().div_(255.0)
            y = self._run_tiled(model, x.contiguous())
            if y.shape[-2:] != (out_h, out_w):
                y = F.interpolate(y, size=(out_h, out_w), mode="bicubic", antialias=True, align_corners=False)
            return y[0].clamp_(0, 1).mul_(255).round_().byte().permute(1, 2, 0).cpu().numpy()

    def release_cache(self) -> None:
        if self.device.type == "mps":
            self.torch.mps.empty_cache()


# --------------------------------------------------------------------------- face restoration
@dataclass
class FaceTrack:
    """Per-job state: last frame's landmarks, used to steady detection jitter between frames."""

    previous: list[np.ndarray] = field(default_factory=list)

    def steady(self, lms: list[np.ndarray]) -> list[np.ndarray]:
        out = []
        for lm in lms:
            size = float(np.linalg.norm(lm[0] - lm[1])) + 1e-6  # eye distance
            best = min(self.previous, key=lambda p: float(np.abs(p - lm).mean()), default=None)
            if best is not None:
                d = float(np.abs(best - lm).mean())
                if d < 0.06 * size:  # jitter, not motion: hold it steady
                    lm = 0.7 * best + 0.3 * lm
            out.append(lm.astype(np.float32))
        self.previous = out
        return out


class FaceDetector:
    """Shared RetinaFace detector (thread-safe): face boxes, scores and 5-point landmarks."""

    _instances: dict[tuple[str, str], "FaceDetector"] = {}
    _create_lock = threading.Lock()

    def __init__(self, model_dir: Path, device: str):
        import torch
        from facexlib.detection import init_detection_model

        self.torch = torch
        self.device = _device(device)
        if not (model_dir / DETECTOR_FILE).exists():
            raise EnhanceUnavailable(f"Face detector not found in {model_dir}. Run scripts/download_models.sh")
        # facexlib only downloads if the file is missing from model_rootpath; it is present (checked above)
        self.net = init_detection_model("retinaface_resnet50", half=False, device=self.device, model_rootpath=str(model_dir))
        self._lock = threading.Lock()

    @classmethod
    def get(cls, model_dir: Path, device: str = "auto") -> "FaceDetector":
        key = (str(model_dir), str(_device(device)))
        with cls._create_lock:
            if key not in cls._instances:
                cls._instances[key] = cls(model_dir, device)
            return cls._instances[key]

    def detect(self, rgb: np.ndarray, min_score: float) -> np.ndarray:
        """(n, 15) rows: x1, y1, x2, y2, score, then 5 landmarks (x, y)."""
        with self._lock, self.torch.inference_mode():
            dets = self.net.detect_faces(np.ascontiguousarray(rgb[..., ::-1]), min_score)  # facexlib expects BGR
        return np.asarray(dets, np.float32).reshape(-1, 15) if dets is not None and len(dets) else np.zeros((0, 15), np.float32)


class SmallFaceGuard:
    """Per-job: keeps small faces natural by easing the upscaler's sharpening off them.

    Detection runs on the GPU in a background thread while the frame is upscaled on the
    Neural Engine, so it costs little time. The protection mask is soft-edged and a bit
    larger than each face, so reusing boxes for a couple of frames doesn't show.
    """

    def __init__(self, detector: FaceDetector, skip_from: float | None = None):
        from concurrent.futures import ThreadPoolExecutor

        self.detector = detector
        self.skip_from = skip_from  # faces at least this big are handled by GFPGAN instead
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="faces")
        self._pending = None
        self._boxes = np.zeros((0, 5), np.float32)
        self._n = 0

    def start(self, src: np.ndarray) -> None:
        """Call before upscaling `src`: starts detection on frames that get one."""
        if self._n % SMALL_FACE_EVERY == 0:
            self._pending = self._pool.submit(self.detector.detect, src.copy(), SMALL_FACE_SCORE)
        self._n += 1

    def apply(self, src: np.ndarray, up: np.ndarray) -> np.ndarray:
        """Blend `up` (upscaled `src`) toward a plain resize over small faces."""
        import cv2

        if self._pending is not None:
            try:
                self._boxes = self._pending.result()[:, :5]
            except Exception:
                log.exception("small-face detection failed; leaving faces to the upscaler")
                self._boxes = np.zeros((0, 5), np.float32)
            self._pending = None
        if not len(self._boxes):
            return up
        h, w = src.shape[:2]
        H2, W2 = up.shape[:2]
        mask = small_face_mask(self._boxes, (H2, W2), W2 / w, H2 / h, self.skip_from)
        if mask is None:
            return up
        x0, y0, x1, y1 = mask[1]
        m = mask[0][..., None]
        gentle = cv2.resize(src, (W2, H2), interpolation=cv2.INTER_CUBIC)[y0:y1, x0:x1].astype(np.float32)
        region = up[y0:y1, x0:x1].astype(np.float32)
        out = up.copy()
        out[y0:y1, x0:x1] = np.clip(np.rint(region - m * (1 - SMALL_FACE_KEEP) * (region - gentle)), 0, 255).astype(np.uint8)
        return out

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def small_face_mask(boxes: np.ndarray, shape: tuple[int, int], sx: float, sy: float, skip_from: float | None = None):
    """Soft protection mask over small faces, cropped to their bounding region: (mask, (x0, y0, x1, y1)) or None.

    Each face gets an ellipse ~1.4x its box with a smooth edge, weighted 1 for faces up to
    SMALL_FACE_FULL px and fading to 0 at SMALL_FACE_MAX px (source pixels).
    """
    H2, W2 = shape
    faces = []
    for x1, y1, x2, y2, *_ in boxes:
        size = min(x2 - x1, y2 - y1)
        if skip_from is not None and size >= skip_from:
            continue
        weight = float(np.clip((SMALL_FACE_MAX - size) / (SMALL_FACE_MAX - SMALL_FACE_FULL), 0.0, 1.0))
        if weight > 0:
            faces.append(((x1 + x2) / 2 * sx, (y1 + y2) / 2 * sy, (x2 - x1) * 0.7 * sx, (y2 - y1) * 0.65 * sy, weight))
    if not faces:
        return None
    reach = 1.35
    x0 = int(max(0, min(cx - rx * reach for cx, _, rx, _, _ in faces)))
    y0 = int(max(0, min(cy - ry * reach for _, cy, _, ry, _ in faces)))
    x1 = int(min(W2, np.ceil(max(cx + rx * reach for cx, _, rx, _, _ in faces))))
    y1 = int(min(H2, np.ceil(max(cy + ry * reach for _, cy, _, ry, _ in faces))))
    if x1 <= x0 or y1 <= y0:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    mask = np.zeros((y1 - y0, x1 - x0), np.float32)
    for cx, cy, rx, ry, weight in faces:
        r = np.sqrt(((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2)
        t = np.clip((reach - r) / (reach - 1.0), 0.0, 1.0)
        mask = np.maximum(mask, weight * t * t * (3 - 2 * t))
    return mask, (x0, y0, x1, y1)


class FaceRestorer:
    _instances: dict[tuple[str, str], "FaceRestorer"] = {}
    _create_lock = threading.Lock()

    def __init__(self, model_dir: Path, device: str):
        import torch

        from .gfpgan_arch import GFPGANv1Clean

        self.torch = torch
        self.device = _device(device)
        self.detector = FaceDetector.get(model_dir, device)
        self.gfpgan = GFPGANv1Clean()
        self.gfpgan.load_state_dict(_load_state(model_dir / GFPGAN_FILE), strict=True)
        self.gfpgan = self.gfpgan.eval().to(self.device)
        self._lock = threading.Lock()
        log.info("GFPGAN + RetinaFace loaded on %s", self.device)

    @classmethod
    def get(cls, model_dir: Path, device: str = "auto") -> "FaceRestorer":
        key = (str(model_dir), str(_device(device)))
        with cls._create_lock:
            if key not in cls._instances:
                cls._instances[key] = cls(model_dir, device)
            return cls._instances[key]

    def detect(self, frame: np.ndarray) -> list[np.ndarray]:
        """5-point landmarks (5, 2) of each face big enough to restore, largest first."""
        import cv2

        h, w = frame.shape[:2]
        k = min(1.0, DETECT_MAX_SIDE / max(h, w))  # detection cost scales with pixels; faces we restore are big
        small = frame if k == 1.0 else cv2.resize(frame, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        faces = []
        for d in self.detector.detect(small, 0.97):
            x1, y1, x2, y2 = np.asarray(d[:4]) / k
            if min(x2 - x1, y2 - y1) >= MIN_FACE_PX:
                faces.append(((x2 - x1) * (y2 - y1), np.asarray(d[5:15], np.float32).reshape(5, 2) / k))
        faces.sort(key=lambda f: -f[0])
        return [lm for _, lm in faces[:MAX_FACES]]

    def restore(self, src: np.ndarray, up: np.ndarray, track: FaceTrack | None = None) -> np.ndarray:
        """Restore faces found in `src` (cleaned frame) and blend them into `up` (its upscaled version)."""
        import cv2

        torch = self.torch
        lms = self.detect(src)
        if track is not None:
            lms = track.steady(lms)
        if not lms:
            return up
        H, W = src.shape[:2]
        h2, w2 = up.shape[:2]
        sx, sy = w2 / W, h2 / H
        crops, affines = [], []
        for lm in lms:
            M, _ = cv2.estimateAffinePartial2D(lm, FACE_TEMPLATE, method=cv2.LMEDS)
            if M is None:
                continue
            crops.append(cv2.warpAffine(src, M, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101))
            affines.append(M)
        if not crops:
            return up
        batch = torch.from_numpy(np.stack(crops)).to(self.device).permute(0, 3, 1, 2).contiguous().float().div(127.5).sub(1.0)
        with self._lock, torch.inference_mode():
            restored = self.gfpgan(batch).clamp(-1, 1).add(1).mul(127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()

        out = up.astype(np.float32)
        for face, M in zip(restored, affines):
            inv = cv2.invertAffineTransform(M)
            inv[0] *= sx  # face -> source coords -> upscaled coords (pixel centres)
            inv[1] *= sy
            inv[0, 2] += (sx - 1) / 2
            inv[1, 2] += (sy - 1) / 2
            pasted = cv2.warpAffine(face, inv, (w2, h2), flags=cv2.INTER_LANCZOS4)
            mask = cv2.warpAffine(np.ones((512, 512), np.float32), inv, (w2, h2), flags=cv2.INTER_LINEAR)
            # soft edge proportional to the face size (as GFPGAN's own paste-back does)
            edge = max(1, int(np.sqrt(mask.sum() / 3)) // 20)
            mask = cv2.erode(mask, np.ones((2 * edge, 2 * edge), np.uint8))
            mask = cv2.GaussianBlur(mask, (2 * edge + 1, 2 * edge + 1), 0)[..., None]
            out = mask * pasted.astype(np.float32) + (1 - mask) * out
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    def release_cache(self) -> None:
        if self.device.type == "mps":
            self.torch.mps.empty_cache()
