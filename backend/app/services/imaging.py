"""Small image toolkit on numpy / scipy / Pillow (no OpenCV).

Frames are RGB uint8 arrays (H, W, 3); masks are uint8 0/255 arrays (H, W).
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.signal import fftconvolve


# --------------------------------------------------------------------------- I/O
def load_mask(path: Path) -> np.ndarray | None:
    try:
        with Image.open(path) as im:
            return to_mask(np.asarray(im.convert("L")))
    except (FileNotFoundError, OSError):
        return None


def save_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray(mask.astype(np.uint8), mode="L").save(path, format="PNG")


def decode_mask_png(data: bytes) -> np.ndarray | None:
    """Accept grayscale/RGB (brightness) or RGBA (alpha) PNGs."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.mode in ("RGBA", "LA") or "transparency" in im.info:
                return np.asarray(im.convert("RGBA"))[..., 3].copy()
            return np.asarray(im.convert("L")).copy()
    except OSError:
        return None


def encode_png(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def decode_image(data: bytes) -> np.ndarray | None:
    try:
        with Image.open(io.BytesIO(data)) as im:
            return np.asarray(im.convert("RGB")).copy()
    except OSError:
        return None


# --------------------------------------------------------------------------- geometry
def resize(img: np.ndarray, width: int, height: int, *, nearest: bool = False) -> np.ndarray:
    if img.shape[1] == width and img.shape[0] == height:
        return img
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BICUBIC
    if img.dtype != np.uint8:
        return np.asarray(Image.fromarray(img.astype(np.float32)).resize((width, height), resample))
    return np.asarray(Image.fromarray(img).resize((width, height), resample))


def to_mask(arr: np.ndarray, threshold: int = 127) -> np.ndarray:
    return np.where(arr > threshold, 255, 0).astype(np.uint8)


def bounding_rect(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0, 0, 0, 0
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def shift(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Translate with zero fill."""
    if dx == 0 and dy == 0:
        return mask
    out = np.zeros_like(mask)
    h, w = mask.shape[:2]
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    out[yd, xd] = mask[ys, xs]
    return out


# --------------------------------------------------------------------------- morphology
def dilate(mask: np.ndarray, radius: float) -> np.ndarray:
    """Grow a 0/255 mask by `radius` px (round structuring element), via distance transform."""
    if radius <= 0 or not mask.any():
        return mask
    dist = ndimage.distance_transform_edt(mask == 0)
    return np.where(dist <= radius, 255, 0).astype(np.uint8)


def erode(mask: np.ndarray, radius: float) -> np.ndarray:
    if radius <= 0:
        return mask
    dist = ndimage.distance_transform_edt(mask > 0)
    return np.where(dist > radius, 255, 0).astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed holes, e.g. the solid centre of an icon whose outline was detected."""
    return np.where(ndimage.binary_fill_holes(mask > 0), 255, 0).astype(np.uint8)


def close_rect(binary: np.ndarray, kx: int, ky: int) -> np.ndarray:
    return ndimage.binary_closing(binary, structure=np.ones((ky, kx), bool), border_value=0)


def white_tophat(gray: np.ndarray, size: int) -> np.ndarray:
    return ndimage.white_tophat(gray, size=(size, size))


# --------------------------------------------------------------------------- filters
def gray(rgb: np.ndarray) -> np.ndarray:
    return (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114).astype(np.float32)


def edges(g: np.ndarray, threshold: float = 90.0) -> np.ndarray:
    """Boolean edge map from Sobel gradient magnitude of a lightly smoothed gray image."""
    f = ndimage.gaussian_filter(g.astype(np.float32), 0.8)
    gx = ndimage.sobel(f, axis=1)
    gy = ndimage.sobel(f, axis=0)
    return np.hypot(gx, gy) > threshold


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur over spatial axes only; returns float32."""
    f = img.astype(np.float32)
    s = (sigma, sigma, 0) if f.ndim == 3 else sigma
    return ndimage.gaussian_filter(f, s, mode="nearest")


def smooth_fill(img: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized convolution: a smooth estimate of masked pixels from their surroundings.

    Used only for low-frequency lighting / colour, never as the visible texture.
    """
    known = (mask == 0).astype(np.float32)
    f = img.astype(np.float32)
    k = known[..., None] if f.ndim == 3 else known
    num = blur(f * k, sigma)
    den = blur(known, sigma)
    den = den[..., None] if f.ndim == 3 else den
    est = num / np.maximum(den, 1e-4)
    out = f.copy()
    sel = mask > 0
    out[sel] = est[sel]
    return out


def feather(mask: np.ndarray, radius: float = 2.0) -> np.ndarray:
    """Alpha in [0,1] (H, W, 1): exactly 1 inside the mask, soft just outside."""
    grown = dilate(mask, 2).astype(np.float32) / 255.0
    soft = ndimage.gaussian_filter(grown, radius)
    return np.maximum(soft, mask.astype(np.float32) / 255.0)[..., None]


def match_template(image: np.ndarray, template: np.ndarray) -> tuple[float, tuple[int, int]]:
    """Normalized cross-correlation (like TM_CCORR_NORMED). Returns (best score, (x, y))."""
    image = image.astype(np.float32)
    template = template.astype(np.float32)
    num = fftconvolve(image, template[::-1, ::-1], mode="valid")
    win = fftconvolve(image * image, np.ones_like(template), mode="valid")
    den = np.sqrt(np.maximum(win, 1e-6) * float((template * template).sum()))
    score = num / np.maximum(den, 1e-6)
    y, x = np.unravel_index(int(np.argmax(score)), score.shape)
    return float(score[y, x]), (int(x), int(y))


def connected_components(binary: np.ndarray):
    """Yield (label_index, (x, y, w, h), area) for each component; also returns the label image."""
    labels, n = ndimage.label(binary, structure=np.ones((3, 3), bool))
    comps = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        ys, xs = sl
        area = int((labels[sl] == i).sum())
        comps.append((i, (xs.start, ys.start, xs.stop - xs.start, ys.stop - ys.start), area))
    return labels, comps
