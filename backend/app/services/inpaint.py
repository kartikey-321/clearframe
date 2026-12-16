"""Inpainting engines (no OpenCV).

* LamaFiller: local big-lama (PyTorch TorchScript) on Apple's GPU (MPS) or CPU.
  Default engine, and the fallback whenever Gemini can't be used.
* GeminiFiller: generative fill of a cropped keyframe via the Gemini API. The masked
  area is painted a flat magenta and the model is asked to fill it in; outputs that
  change anything outside the mask are rejected.
* HybridInpainter: keyframes are filled by a model. Every frame then takes *texture*
  (high frequencies) interpolated from the neighbouring model keyframes and *lighting*
  (low frequencies) from its own surroundings, plus a light temporal blend against the
  previous output to suppress flicker.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import imaging as im

log = logging.getLogger(__name__)

MAGENTA = (255, 0, 255)
GEMINI_PROMPT = (
    "This image has a solid magenta (#FF00FF) region where pixels are missing. "
    "Fill in only the magenta region so it continues the surrounding scene naturally: "
    "match texture, lighting, colour, grain and perspective. Do not add any text, logos "
    "or new objects, and do not change, crop, shift or restyle anything outside the magenta "
    "region. Return the full image at the same framing."
)
_ASPECTS = {"1:1": 1.0, "4:3": 4 / 3, "3:4": 3 / 4, "16:9": 16 / 9, "9:16": 9 / 16, "3:2": 1.5, "2:3": 2 / 3, "5:4": 1.25, "4:5": 0.8}


class EngineUnavailable(RuntimeError):
    pass


# --------------------------------------------------------------------------- geometry
@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0


def context_box(mask_bbox: tuple[int, int, int, int], track: list[list[int]] | None, W: int, H: int) -> Box:
    """A roughly square crop around the mark (and its motion range) with context to spare."""
    x, y, w, h = mask_bbox
    if track:
        dx = [t[0] for t in track]
        dy = [t[1] for t in track]
        x, w = x + min(dx), w + max(dx) - min(dx)
        y, h = y + min(dy), h + max(dy) - min(dy)
    side_w = min(W, int(max(w, h) * 1.5 + 96))
    side_h = min(H, int(max(w, h) * 1.5 + 96))
    side_w, side_h = max(side_w, min(W, w + 64)), max(side_h, min(H, h + 64))
    cx, cy = x + w / 2, y + h / 2
    x0 = int(np.clip(cx - side_w / 2, 0, W - side_w))
    y0 = int(np.clip(cy - side_h / 2, 0, H - side_h))
    return Box(x0, y0, x0 + side_w, y0 + side_h)


# --------------------------------------------------------------------------- local LaMa
class LamaFiller:
    """big-lama TorchScript model. One shared instance per process (loaded lazily, thread-safe)."""

    _instances: dict[tuple[str, str], "LamaFiller"] = {}
    _create_lock = threading.Lock()

    def __init__(self, model_path: Path, device: str, max_side: int):
        import torch

        if not model_path.exists():
            raise EngineUnavailable(f"LaMa model not found at {model_path}. Run scripts/download_models.sh")
        self.torch = torch
        self.device = torch.device(device)
        self.model = torch.jit.load(str(model_path), map_location=self.device).eval()
        self.max_side = max_side
        self._lock = threading.Lock()
        self.last_error: str | None = None
        self.fatal_error: str | None = None
        log.info("LaMa loaded on %s", self.device)

    @classmethod
    def get(cls, model_path: Path, device_pref: str = "auto", max_side: int = 768) -> "LamaFiller":
        import torch

        device = device_pref
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        key = (str(model_path), device)
        with cls._create_lock:
            if key not in cls._instances:
                cls._instances[key] = cls(model_path, device, max_side)
            return cls._instances[key]

    def fill(self, crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
        torch = self.torch
        h, w = crop.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        sw, sh = max(8, int(round(w * s))), max(8, int(round(h * s)))
        img = im.resize(crop, sw, sh)
        m = im.to_mask(im.resize(mask, sw, sh, nearest=True))
        if s < 1.0:  # keep the mask fully covering the mark after downscaling
            m = im.dilate(m, 1)
        ph, pw = (-sh) % 8, (-sw) % 8
        img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        m = np.pad(m, ((0, ph), (0, pw)), mode="constant")

        t_img = torch.from_numpy(img).permute(2, 0, 1)[None].float().div(255.0)
        t_mask = torch.from_numpy((m > 0).astype(np.float32))[None, None]
        with self._lock, torch.inference_mode():
            out = self.model(t_img.to(self.device), t_mask.to(self.device))
            out = out[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().cpu().numpy()
        out = out[:sh, :sw]
        return im.resize(out, w, h) if (sw, sh) != (w, h) else out

    def release_cache(self) -> None:
        if self.device.type == "mps":
            self.torch.mps.empty_cache()


# --------------------------------------------------------------------------- Gemini (optional)
class GeminiFiller:
    def __init__(self, api_key: str, model: str, max_side: int = 1024, retries: int = 2):
        from google import genai  # imported lazily: optional at runtime

        self._client = genai.Client(api_key=api_key)
        self.model = model
        self.max_side = max_side
        self.retries = retries
        self.last_error: str | None = None
        self.fatal_error: str | None = None

    def fill(self, crop: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
        """Return a crop-sized RGB image, or None if Gemini failed / was unusable."""
        from google.genai import errors, types

        if self.fatal_error:  # key/quota/model problem already seen: don't keep hammering the API
            return None
        h, w = crop.shape[:2]
        prepared = crop.copy()
        prepared[mask > 0] = MAGENTA
        s = min(1.0, self.max_side / max(h, w))
        if s < 1.0:
            prepared = im.resize(prepared, int(w * s), int(h * s))
        aspect = min(_ASPECTS, key=lambda k: abs(np.log(_ASPECTS[k]) - np.log(w / h)))
        config = types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio=aspect),
        )
        contents = [GEMINI_PROMPT, types.Part.from_bytes(data=im.encode_png(prepared), mime_type="image/png")]

        for attempt in range(self.retries + 1):
            try:
                resp = self._client.models.generate_content(model=self.model, contents=contents, config=config)
                img = _first_image(resp)
                if img is None:
                    self.last_error = "Gemini returned no image (possibly blocked by safety filters)"
                    log.warning("%s (attempt %d)", self.last_error, attempt + 1)
                    continue
                out = im.resize(img, w, h)
                if _usable(crop, out, mask):
                    return out
                self.last_error = "Gemini output changed the image outside the mask"
                log.warning("%s (attempt %d)", self.last_error, attempt + 1)
            except errors.APIError as exc:
                self.last_error = _describe_api_error(exc, self.model)
                log.warning("Gemini call failed (attempt %d): %s", attempt + 1, exc)
                if _is_fatal(exc):
                    self.fatal_error = self.last_error
                    return None
                time.sleep(1.5 * (attempt + 1))
            except Exception as exc:  # network errors etc.
                self.last_error = f"Gemini request failed: {exc}"[:200]
                log.warning("Gemini call failed (attempt %d): %s", attempt + 1, exc)
                time.sleep(1.5 * (attempt + 1))
        return None


def _is_fatal(exc) -> bool:
    """Errors that won't fix themselves by retrying within this job."""
    msg = str(exc)
    if exc.code in (400, 401, 403, 404):
        return True
    return exc.code == 429 and ("limit: 0" in msg or "per day" in msg)


def _describe_api_error(exc, model: str) -> str:
    msg = str(exc)
    if exc.code == 429 and "limit: 0" in msg:
        return f"Gemini quota is 0 for {model} on the free tier; enable billing on the API key's Google Cloud project"
    if exc.code == 429:
        return "Gemini rate limit / quota exceeded"
    if exc.code in (401, 403) or "API key not valid" in msg:
        return "Gemini rejected the API key"
    if exc.code == 404:
        return f"Gemini model '{model}' not found for this key"
    return f"Gemini error {exc.code}: {getattr(exc, 'message', '') or msg}"[:200]


def _first_image(resp) -> np.ndarray | None:
    for cand in resp.candidates or []:
        for part in (cand.content.parts if cand.content else None) or []:
            data = getattr(part, "inline_data", None)
            if data is not None and data.data:
                img = im.decode_image(data.data)
                if img is not None:
                    return img
    return None


def _usable(original: np.ndarray, out: np.ndarray, mask: np.ndarray) -> bool:
    """Reject outputs that moved/restyled the unmasked area or left magenta behind."""
    outside = im.erode(np.where(mask == 0, 255, 0).astype(np.uint8), 4) > 0
    if outside.sum() > 100:
        diff = np.abs(original.astype(np.int16) - out.astype(np.int16)).mean(axis=2)[outside]
        if float(np.median(diff)) > 18:
            return False
    inside = out[mask > 0].astype(np.int16)
    if len(inside):
        magenta = (inside[:, 0] > 200) & (inside[:, 2] > 200) & (inside[:, 1] < 80)
        if magenta.mean() > 0.02:
            return False
    return True


# --------------------------------------------------------------------------- temporal compositor
class HybridInpainter:
    """Per-frame compositor driven by model-filled keyframes."""

    def __init__(self, crop_shape: tuple[int, int], region: Box, mark_size: int, temporal: bool):
        """`region` (crop coordinates) bounds every mask position; detail is stored only there."""
        self.crop_shape = crop_shape
        self.region = region
        self.sigma = float(np.clip(mark_size / 6, 3, 24))
        self.keys: list[int] = []
        self.detail: dict[int, np.ndarray] = {}
        self.temporal = temporal
        self.prev_out: np.ndarray | None = None
        self.prev_crop: np.ndarray | None = None
        self._aux_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def add_keyframe(self, idx: int, filled: np.ndarray) -> None:
        """Keep only the high-frequency detail (int16) inside the region to bound memory."""
        f = filled.astype(np.float32)
        r = self.region
        self.detail[idx] = (f - im.blur(f, self.sigma))[r.y0 : r.y1, r.x0 : r.x1].astype(np.int16)
        self.keys = sorted(self.detail)

    def _detail_at(self, idx: int) -> np.ndarray:
        if not self.keys:
            raise EngineUnavailable("No keyframes could be inpainted")
        full = np.zeros((*self.crop_shape, 3), np.float32)
        r = self.region
        full[r.y0 : r.y1, r.x0 : r.x1] = self._region_detail(idx)
        return full

    def _region_detail(self, idx: int) -> np.ndarray:
        pos = int(np.searchsorted(self.keys, idx))
        if pos < len(self.keys) and self.keys[pos] == idx:
            return self.detail[idx].astype(np.float32)
        a = self.keys[max(0, pos - 1)]
        b = self.keys[min(len(self.keys) - 1, pos)]
        if a == b or idx <= a:
            return self.detail[a].astype(np.float32)
        if idx >= b:
            return self.detail[b].astype(np.float32)
        t = (idx - a) / (b - a)
        return (1 - t) * self.detail[a].astype(np.float32) + t * self.detail[b].astype(np.float32)

    def process(self, idx: int, crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            self.prev_out, self.prev_crop = crop, crop
            return crop
        alpha, ring = self._mask_aux(mask)
        # lighting/colour from this frame's surroundings, texture from the model keyframes
        fill = np.clip(self._low(crop, mask) + self._detail_at(idx), 0, 255)

        if self.temporal and self.prev_out is not None and self.prev_crop is not None:
            change = float(np.abs(crop.astype(np.int16) - self.prev_crop.astype(np.int16))[ring].mean()) if ring.any() else 99.0
            w = 0.45 * float(np.exp(-change / 6.0))  # still scene -> more smoothing
            if w > 0.02:
                fill = (1 - w) * fill + w * self.prev_out.astype(np.float32)

        out = (crop.astype(np.float32) * (1 - alpha) + fill * alpha).round().astype(np.uint8)
        self.prev_out, self.prev_crop = out, crop
        return out

    def _low(self, crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Low-frequency estimate, computed at reduced resolution (it's smooth anyway)."""
        h, w = crop.shape[:2]
        f = max(1, int(self.sigma / 3))
        if f == 1:
            return im.blur(im.smooth_fill(crop, mask, self.sigma * 1.5), self.sigma)
        sw, sh = max(8, w // f), max(8, h // f)
        small = im.resize(crop, sw, sh)
        small_mask = im.dilate(im.to_mask(im.resize(mask, sw, sh, nearest=True)), 1)
        s = self.sigma / f
        low = im.blur(im.smooth_fill(small, small_mask, s * 1.5), s)
        return np.stack([im.resize(low[..., c], w, h) for c in range(3)], axis=-1)

    def _mask_aux(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        key = hash(mask.tobytes())
        cached = self._aux_cache.get(key)
        if cached is None:
            alpha = im.feather(mask)
            ring = (im.dilate(mask, 7) > 0) & (mask == 0)
            if len(self._aux_cache) > 64:
                self._aux_cache.clear()
            cached = self._aux_cache[key] = (alpha, ring)
        return cached
