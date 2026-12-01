"""Inpainting engines.

* OpenCV (Telea): fast, local, per-frame. Used for the Fast tier and as fallback.
* Gemini: generative fill of a cropped keyframe. The masked area is painted a flat
  magenta and the model is asked to fill it in; the result is sanity-checked so a
  model that re-draws the whole crop (or refuses) falls back to OpenCV.
* HybridInpainter: frames between Gemini keyframes take *texture* (high
  frequencies) interpolated from the neighbouring keyframes and *lighting* (low
  frequencies) from the current frame, then get a light temporal blend against the
  previous output to suppress flicker.
"""

from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

MAGENTA = (255, 0, 255)  # BGR == RGB for magenta
GEMINI_PROMPT = (
    "This image has a solid magenta (#FF00FF) region where pixels are missing. "
    "Fill in only the magenta region so it continues the surrounding scene naturally: "
    "match texture, lighting, colour, grain and perspective. Do not add any text, logos "
    "or new objects, and do not change, crop, shift or restyle anything outside the magenta "
    "region. Return the full image at the same framing."
)
_ASPECTS = {"1:1": 1.0, "4:3": 4 / 3, "3:4": 3 / 4, "16:9": 16 / 9, "9:16": 9 / 16, "3:2": 1.5, "2:3": 2 / 3, "5:4": 1.25, "4:5": 0.8}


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


def shifted(mask_crop: np.ndarray, dx: int, dy: int) -> np.ndarray:
    if dx == 0 and dy == 0:
        return mask_crop
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(mask_crop, m, (mask_crop.shape[1], mask_crop.shape[0]), flags=cv2.INTER_NEAREST)


def feather(mask: np.ndarray, radius: float = 2.0) -> np.ndarray:
    """Alpha in [0,1], exactly 1 inside the mask, soft just outside it."""
    grown = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    soft = cv2.GaussianBlur(grown.astype(np.float32) / 255.0, (0, 0), radius)
    return np.maximum(soft, mask.astype(np.float32) / 255.0)[..., None]


# --------------------------------------------------------------------------- engines
def opencv_fill(crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return crop
    radius = int(np.clip(min(crop.shape[:2]) / 80, 3, 9))
    return cv2.inpaint(crop, mask, radius, cv2.INPAINT_TELEA)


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
        """Return a crop-sized BGR image, or None if Gemini failed / was unusable."""
        from google.genai import types

        h, w = crop.shape[:2]
        prepared = crop.copy()
        prepared[mask > 0] = MAGENTA
        s = min(1.0, self.max_side / max(h, w))
        if s < 1.0:
            prepared = cv2.resize(prepared, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        buf = io.BytesIO()
        Image.fromarray(cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)).save(buf, format="PNG")
        aspect = min(_ASPECTS, key=lambda k: abs(np.log(_ASPECTS[k]) - np.log(w / h)))

        config = types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio=aspect),
        )
        contents = [GEMINI_PROMPT, types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")]

        from google.genai import errors

        if self.fatal_error:  # key/quota/model problem already seen: don't keep hammering the API
            return None
        for attempt in range(self.retries + 1):
            try:
                resp = self._client.models.generate_content(model=self.model, contents=contents, config=config)
                img = _first_image(resp)
                if img is None:
                    self.last_error = "Gemini returned no image (possibly blocked by safety filters)"
                    log.warning("%s (attempt %d)", self.last_error, attempt + 1)
                    continue
                out = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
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
                arr = np.frombuffer(data.data, np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    return img
    return None


def _usable(original: np.ndarray, out: np.ndarray, mask: np.ndarray) -> bool:
    """Reject outputs that moved/restyled the unmasked area or left magenta behind."""
    outside = cv2.erode((mask == 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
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
    """Per-frame compositor. With no keyframes it is OpenCV + optional temporal smoothing."""

    def __init__(self, keyframes: dict[int, np.ndarray] | None, crop_size: tuple[int, int], mark_size: int, temporal: bool):
        self.keys = sorted(keyframes) if keyframes else []
        self.sigma = float(np.clip(mark_size / 6, 3, 24))
        # store only high-frequency detail (int16) to keep memory small
        self.detail = {k: self._highpass(v) for k, v in (keyframes or {}).items()}
        self.temporal = temporal
        self.prev_out: np.ndarray | None = None
        self.prev_crop: np.ndarray | None = None

    def _highpass(self, img: np.ndarray) -> np.ndarray:
        f = img.astype(np.float32)
        return (f - cv2.GaussianBlur(f, (0, 0), self.sigma)).astype(np.int16)

    def _detail_at(self, idx: int) -> np.ndarray | None:
        if not self.keys:
            return None
        pos = np.searchsorted(self.keys, idx)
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
        base = opencv_fill(crop, mask).astype(np.float32)
        detail = self._detail_at(idx)
        if detail is not None:
            low = cv2.GaussianBlur(base, (0, 0), self.sigma)
            fill = np.clip(low + detail, 0, 255)
        else:
            fill = base

        if self.temporal and self.prev_out is not None and self.prev_crop is not None:
            ring = (cv2.dilate(mask, np.ones((15, 15), np.uint8)) > 0) & (mask == 0)
            change = float(np.abs(crop.astype(np.int16) - self.prev_crop.astype(np.int16))[ring].mean()) if ring.any() else 99.0
            w = 0.45 * float(np.exp(-change / 6.0))  # still scene -> more smoothing
            if w > 0.02:
                fill = (1 - w) * fill + w * self.prev_out.astype(np.float32)

        alpha = feather(mask)
        out = (crop.astype(np.float32) * (1 - alpha) + fill * alpha).round().astype(np.uint8)
        self.prev_out, self.prev_crop = out, crop
        return out
