"""Exact removal of the Flow / Veo sparkle by reverse alpha blending.

The mark is a semi-transparent white four-point star composited over the video:

    shown = a * A(x) * 255 + (1 - a * A(x)) * original

where A(x) in [0, 1] is the star's (anti-aliased) coverage and `a` its opacity. Knowing
A and a, the original pixels come back exactly:

    original = (shown - a * A * 255) / (1 - a * A)

Nothing is invented, so no ghost, smudge or dot is left behind (which is what any
inpainting model, however good, tends to leave on a mark this size).

Brightness and colour are undone separately. Video stores colour at half resolution and
compresses it harder, so in the decoded frames the star's effect on colour is weaker and
softer than on brightness (on a 360p re-encode it is often ~half as strong). Undoing both
with the brightness opacity over-corrects the colour and leaves a dark or tinted star on
dark backgrounds, so the colour gets its own fitted strength and blur.

A(x) is a measured template (assets/flow_sparkle.npy: the star's coverage estimated
per pixel from real Flow clips, symmetrised over the star's 8 symmetries). For each
video we locate it, then fit centre, scale and opacity so that the inverted frames
show no trace of the star's outline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

from . import imaging as im
from . import media

TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "assets" / "flow_sparkle.npz"
WHITE = 255.0
MIN_NCC = 0.45  # template-match correlation needed to call it "the sparkle" (unmarked clips score < 0.2)
MAX_OFFSET = 0.1  # ...and it must sit within this fraction of the short side from Flow's usual spot
MAX_RESIDUAL = 1.6  # outline edge energy after inversion vs. the surrounding scene (Flow clips: ~1.0)
# A small, re-encoded star keeps more compression noise on its outline: the Flow sparkle in 360p copies scores
# 1.1 / 1.7 / 2.7 at CRF 18 / 23 / 28, while a differently shaped star scores 3.2 (360p) and 3.5 (480p).
MAX_RESIDUAL_SHRUNK = 2.2
FLOW_ALPHA = 0.298  # Flow's opacity: 0.278-0.304 (median 0.298) over 38 original 720p clips
# Below 720p a clip is a shrunk copy of Flow's output. Shrinking keeps the opacity, but compression biases its
# estimate upward (~0.33 at CRF 26), so within this range the known value is used instead of the estimate.
SHRUNK_ALPHA_RANGE = (0.24, 0.40)
SHRUNK_BELOW = 0.9  # star size relative to Flow's 720p star under which the clip counts as shrunk
CHROMA_BLURS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)  # colour softness candidates (px)
CHROMA_MIN = 0.5  # lowest colour opacity, as a fraction of the brightness opacity

# BT.601 full-range RGB <-> Y'CbCr with chroma centred on 0, as video decoders use. White is (255, 0, 0).
_TO_YCC = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]], np.float32)
_TO_RGB = np.linalg.inv(_TO_YCC).astype(np.float32)


@dataclass
class Sparkle:
    cx: float  # centre, pixel-index coordinates
    cy: float
    r: float  # half-width at 50% coverage (px)
    alpha: float  # opacity of the white overlay
    score: float = 0.0  # fraction of the star's outline energy removed by the inversion
    ncc: float = 0.0  # template match correlation
    residual: float = 0.0  # outline edge energy left vs. the scene around it (~1 = no trace)
    chroma_alpha: float = -1.0  # opacity seen in the colour channels; < 0: same as `alpha` (older detections)
    chroma_blur: float = 0.0  # extra softness of the star in the colour channels (px)

    def to_dict(self) -> dict:
        return {k: round(float(v), 4) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Sparkle | None":
        try:
            fields = ("cx", "cy", "r", "alpha", "score", "ncc", "residual", "chroma_alpha", "chroma_blur")
            return cls(**{k: float(d[k]) for k in fields if k in d})
        except (TypeError, KeyError):
            return None


@dataclass(frozen=True)
class _Template:
    alpha: np.ndarray  # coverage on the 720p pixel grid it was measured on (not resampled)
    cx: float  # star centre within `alpha`, pixel-index coordinates (fractional)
    cy: float
    r: float  # half-width at 50% coverage
    ref_short_side: int


@lru_cache(maxsize=1)
def template() -> _Template:
    with np.load(TEMPLATE_PATH) as z:
        return _Template(z["alpha"].astype(np.float32), float(z["cx"]), float(z["cy"]), float(z["r"]), int(z["ref_short_side"]))


def coverage(shape: tuple[int, int], cx: float, cy: float, r: float, ox: float = 0, oy: float = 0) -> np.ndarray:
    """Star coverage A (h, w) for a crop whose top-left pixel is (ox, oy).

    Smaller than Flow's own 720p star means the video was shrunk from Flow's output, so the
    star is drawn at 720p and shrunk with a bicubic filter like video tools do. That keeps the
    filter's slight edge overshoot (A a little below 0 / above 1 at the edge), which the plain
    template doesn't have, and which otherwise shows as a faint outline after removal.
    """
    t = template()
    k = r / t.r
    if k < SHRUNK_BELOW:
        from PIL import Image

        h, w = shape
        hh, ww = max(1, round(h / k)), max(1, round(w / k))
        sy, sx = hh / h, ww / w
        hi = _coverage((hh, ww), (cx - ox + 0.5) * sx - 0.5, (cy - oy + 0.5) * sy - 0.5, r * (sx + sy) / 2)
        lo = np.asarray(Image.fromarray(hi.astype(np.float32), "F").resize((w, h), Image.Resampling.BICUBIC), np.float32)
        return np.clip(lo, -0.15, 1.15)
    return _coverage(shape, cx - ox, cy - oy, r)


def is_shrunk(s: "Sparkle") -> bool:
    return s.r / template().r < SHRUNK_BELOW


def max_residual(s: "Sparkle") -> float:
    """Highest outline residual at which this star still counts as the Flow sparkle."""
    return MAX_RESIDUAL_SHRUNK if is_shrunk(s) else MAX_RESIDUAL


def _coverage(shape: tuple[int, int], cx: float, cy: float, r: float) -> np.ndarray:
    """The template resampled to centre (cx, cy) and half-width r, in [0, 1]."""
    t = template()
    a = t.alpha
    k = r / t.r
    cov = ndimage.affine_transform(a, [1 / k, 1 / k], offset=[t.cy - cy / k, t.cx - cx / k], output_shape=shape, order=3, cval=0.0)
    return np.clip(cov, 0.0, 1.0)


def sparkle_coverage(shape: tuple[int, int], s: Sparkle, ox: float = 0, oy: float = 0) -> np.ndarray:
    return coverage(shape, s.cx, s.cy, s.r, ox, oy)


def bbox(s: Sparkle, W: int, H: int, pad: int = 4) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the star's footprint plus `pad`, clipped to the frame."""
    t = template()
    ext = max(t.alpha.shape) / 2 * s.r / t.r + pad
    return (max(0, int(np.floor(s.cx - ext))), max(0, int(np.floor(s.cy - ext))),
            min(W, int(np.ceil(s.cx + ext)) + 1), min(H, int(np.ceil(s.cy + ext)) + 1))  # fmt: skip


def mask(s: Sparkle, W: int, H: int, grow: float = 1.5) -> np.ndarray:
    """uint8 0/255 full-frame mask of the star (for display and as the region we touch)."""
    x0, y0, x1, y1 = bbox(s, W, H)
    out = np.zeros((H, W), np.uint8)
    cov = coverage((y1 - y0, x1 - x0), s.cx, s.cy, s.r, x0, y0)
    out[y0:y1, x0:x1] = np.where(cov > 0.01, 255, 0)
    return im.dilate(out, grow)


def invert(frame: np.ndarray, cov: np.ndarray, alpha: float) -> np.ndarray:
    """Undo the overlay on float pixels. frame (h, w) or (h, w, 3)."""
    a = alpha * cov
    if frame.ndim == 3:
        a = a[..., None]
    return (frame - a * WHITE) / np.maximum(1.0 - a, 1e-3)


def seam(cov: np.ndarray) -> np.ndarray:
    """uint8 mask of the star's anti-aliased rim, where compression leaves a hairline.

    Only the partly covered pixels themselves: a wider band covers most of a small star
    (about half of it even at 720p) and smoothing it there blurs the scene's texture.
    """
    return np.where((cov > 0.04) & (cov < 0.96), 255, 0).astype(np.uint8)


def chroma_coverage(cov: np.ndarray, blur: float) -> np.ndarray:
    return ndimage.gaussian_filter(cov, blur) if blur > 0 else cov


def invert_ycc(frame: np.ndarray, cov: np.ndarray, alpha: float, chroma_alpha: float, chroma_cov: np.ndarray) -> np.ndarray:
    """Undo the overlay on float RGB pixels, brightness and colour with their own coverage/opacity."""
    ycc = frame @ _TO_YCC.T
    ycc[..., 0] = invert(ycc[..., 0], cov, alpha)  # white's luma is 255
    ycc[..., 1:] /= np.maximum(1.0 - chroma_alpha * chroma_cov, 1e-3)[..., None]  # white has no colour
    return ycc @ _TO_RGB.T


def remove(
    crop: np.ndarray,
    cov: np.ndarray,
    alpha: float,
    rim: np.ndarray | None = None,
    chroma_alpha: float = -1.0,
    chroma_cov: np.ndarray | None = None,
) -> np.ndarray:
    """Clean an RGB uint8 crop: exact inversion, then smooth the rim hairline away."""
    x = crop.astype(np.float32)
    if chroma_alpha < 0:  # older detections: one opacity for all channels
        inv = invert(x, cov, alpha)
    else:
        inv = invert_ycc(x, cov, alpha, chroma_alpha, cov if chroma_cov is None else chroma_cov)
    rim = seam(cov) if rim is None else rim
    if rim.any():  # a 3x3 median removes a 1 px hairline but keeps texture and real edges (smoothing blurs them)
        sel = rim > 0
        inv[sel] = ndimage.median_filter(inv, size=(3, 3, 1) if inv.ndim == 3 else 3)[sel]
    return np.clip(np.rint(inv), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- fitting


def _edge_energy(imgs: list[np.ndarray], band: np.ndarray) -> float:
    total = 0.0
    for g in imgs:
        total += float((np.hypot(ndimage.sobel(g, 1), ndimage.sobel(g, 0)) * band).sum())
    return total


def _band(cov: np.ndarray) -> np.ndarray:
    """Weights along the star's outline."""
    hard = (cov > 0.5).astype(np.float32)
    return ndimage.gaussian_filter(np.hypot(ndimage.sobel(hard, 0), ndimage.sobel(hard, 1)), 1.0)


def _objective(grays: list[np.ndarray], ox: int, oy: int, cx: float, cy: float, r: float, alpha: float) -> float:
    """Outline edge energy left after inversion, relative to before (lower is better).

    Relative, so the fit can't 'win' by shrinking the star or sliding it onto a flat area.
    """
    cov = coverage(grays[0].shape, cx, cy, r, ox, oy)
    band = _band(cov)
    before = _edge_energy(grays, band)
    if before <= 1e-6:
        return 1.0
    return _edge_energy([invert(g, cov, alpha) for g in grays], band) / before


def expected_center(W: int, H: int) -> tuple[float, float]:
    """Where Flow puts the sparkle: inset from the bottom-right corner by ~1/6 of the short side."""
    m = min(W, H) / 6
    return W - m - 0.5, H - m - 0.5


def _locate(median: np.ndarray) -> tuple[float, float, float, float] | None:
    """Template match in the bottom-right, weighted toward the usual spot: (cx, cy, r, ncc)."""
    h, w = median.shape
    ex, ey = expected_center(w, h)
    sigma = 0.08 * min(w, h)
    t = template()
    r0 = t.r * min(w, h) / t.ref_short_side
    x0, y0 = int(w * 0.5), int(h * 0.5)
    region = median[y0:, x0:].astype(np.float32)
    hp = region - ndimage.gaussian_filter(region, max(4.0, r0))
    best = None
    for r in r0 * np.linspace(0.6, 1.6, 15):
        size = int(np.ceil(r * 3.6)) | 1
        if size >= min(hp.shape):
            continue
        c = (size - 1) / 2
        t = coverage((size, size), c, c, r)
        t = t - t.mean()
        t /= np.linalg.norm(t) + 1e-6
        num = fftconvolve(hp, t[::-1, ::-1], mode="valid")
        local = fftconvolve(hp * hp, np.ones_like(t), mode="valid")
        ncc = num / np.sqrt(np.maximum(local, t.size * 9.0))  # noise floor: flat areas can't fake a match
        yy, xx = np.mgrid[0 : ncc.shape[0], 0 : ncc.shape[1]]
        prior = np.exp(-(((x0 + xx + c - ex) ** 2 + (y0 + yy + c - ey) ** 2) / (2 * sigma**2)))
        weighted = ncc * (0.5 + 0.5 * prior)
        y, x = np.unravel_index(int(np.argmax(weighted)), ncc.shape)
        if best is None or weighted[y, x] > best[4]:
            best = (x0 + x + c, y0 + y + c, float(r), float(ncc[y, x]), float(weighted[y, x]))
    return best[:4] if best else None


def _interior_alpha(grays: list[np.ndarray], ox: int, oy: int, cx: float, cy: float, r: float) -> float | None:
    """Median of (I - B) / (255 - B) over the star's core, B a smooth fill from outside the star."""
    shape = grays[0].shape
    unknown = im.dilate(np.where(coverage(shape, cx, cy, r, ox, oy) > 0.01, 255, 0).astype(np.uint8), 3)
    core = coverage(shape, cx, cy, r * 0.6, ox, oy) > 0.95  # still well inside the star, but enough pixels at 360p
    if core.sum() < 6:
        return None
    vals = []
    for g in grays:
        bg = im.smooth_fill(g, unknown, max(2.0, r * 0.4))
        ok = core & (WHITE - bg > 25)
        if ok.sum() >= 4:
            vals.append((g[ok] - bg[ok]) / (WHITE - bg[ok]))
    if not vals:
        return None
    return float(np.median(np.concatenate(vals)))


def fit(path: Path, info: media.VideoInfo, sample_frames: int = 12) -> Sparkle | None:
    """Find and fit the sparkle. Returns None if the video doesn't contain it."""
    from scipy.optimize import minimize, minimize_scalar

    W, H = info.width, info.height
    every = max(1, info.frame_count // sample_frames)
    grays_full = [f.astype(np.float32) for f in media.iter_frames(path, W, H, gray=True, select_every=every)][:sample_frames]
    if not grays_full:
        return None
    loc = _locate(np.median(np.stack(grays_full), axis=0))
    if loc is None or loc[3] < MIN_NCC:
        return None
    cx, cy, r, ncc = loc
    ex, ey = expected_center(W, H)
    if np.hypot(cx - ex, cy - ey) > MAX_OFFSET * min(W, H):
        return None

    pad = int(r * 2.2) + 6
    ox, oy = int(max(0, cx - pad)), int(max(0, cy - pad))
    x1, y1 = int(min(W, cx + pad)), int(min(H, cy + pad))
    grays = [g[oy:y1, ox:x1] for g in grays_full]

    alpha = _interior_alpha(grays, ox, oy, cx, cy, r)
    if alpha is None:  # too small or too bright to measure: start from Flow's usual opacity, the fit refines it
        alpha = FLOW_ALPHA
    if not 0.05 <= alpha <= 0.8:
        return None

    # opacity first (1-D, robust), then centre / scale / opacity together with small, explicit steps
    def obj(dx: float, dy: float, dk: float, a: float) -> float:
        if not (abs(dx) < r * 0.3 and abs(dy) < r * 0.3 and abs(dk) < 0.25 and 0.02 < a < 0.9):
            return 10.0
        return _objective(grays, ox, oy, cx + dx, cy + dy, r * (1 + dk), a)

    a1 = minimize_scalar(lambda a: obj(0, 0, 0, a), bounds=(max(0.03, alpha * 0.5), min(0.9, alpha * 1.6)), method="bounded").x
    x0 = np.array([0.0, 0.0, 0.0, a1])
    simplex = np.vstack([x0, x0 + [0.6, 0, 0, 0], x0 + [0, 0.6, 0, 0], x0 + [0, 0, 0.03, 0], x0 + [0, 0, 0, 0.03]])
    res = minimize(lambda v: obj(*v), x0, method="Nelder-Mead",
                   options={"initial_simplex": simplex, "xatol": 0.002, "fatol": 1e-5, "maxiter": 400})  # fmt: skip
    dx, dy, dk, va = (float(v) for v in res.x)
    vx, vy, vr = cx + dx, cy + dy, r * (1 + dk)
    score = float(1.0 - res.fun)
    if score < 0.05 or not 0.05 <= va <= 0.8:
        return None
    s = Sparkle(float(vx), float(vy), float(vr), float(va), score=score, ncc=float(ncc))
    if is_shrunk(s) and SHRUNK_ALPHA_RANGE[0] <= s.alpha <= SHRUNK_ALPHA_RANGE[1]:
        s.alpha = FLOW_ALPHA
    s.chroma_alpha, s.chroma_blur = fit_chroma(path, info, s, every, sample_frames)
    s.residual = residual(grays_full, s)
    # a different-shaped mark would leave its outline behind: let the generic detector handle it
    return s if s.residual <= max_residual(s) else None


def fit_chroma(path: Path, info: media.VideoInfo, s: Sparkle, every: int = 1, sample_frames: int = 12) -> tuple[float, float]:
    """(opacity, blur) of the star in the colour channels: whatever leaves the least star outline in Cb/Cr."""
    from scipy.optimize import minimize_scalar

    x0, y0, x1, y1 = bbox(s, info.width, info.height, pad=8)
    crops = list(media.iter_frames(path, info.width, info.height, select_every=every, crop=(x0, y0, x1 - x0, y1 - y0)))
    chroma = [(c.astype(np.float32) @ _TO_YCC.T)[..., 1:] for c in crops[:sample_frames]]
    if not chroma:
        return -1.0, 0.0
    cov = sparkle_coverage((y1 - y0, x1 - x0), s, x0, y0)
    band = ndimage.gaussian_filter(_band(cov), 1.0)  # colour edges are soft: look a little wider
    if float(np.mean([np.abs(c).mean() for c in chroma])) < 2.0:  # grey scene: colour can't be measured or go wrong
        return s.alpha, 0.0

    def leftover(a: float, cc: np.ndarray) -> float:
        out = [c / np.maximum(1.0 - a * cc, 1e-3)[..., None] for c in chroma]
        return sum(_edge_energy([o[..., k] for o in out], band) for k in (0, 1))

    best = (np.inf, s.alpha, 0.0)
    for blur in CHROMA_BLURS:
        cc = chroma_coverage(cov, blur)
        # colour is never affected more than brightness, and on real clips ~0.6x as much; a scene with little
        # colour can't pin it down, so keep it in a plausible range rather than letting it drift to 0
        r = minimize_scalar(lambda a: leftover(a, cc), bounds=(s.alpha * CHROMA_MIN, s.alpha), method="bounded")
        if r.fun < best[0]:
            best = (float(r.fun), float(r.x), blur)
    return best[1], best[2]


def residual(grays_full: list[np.ndarray], s: Sparkle) -> float:
    """Edge energy on the star's outline after inversion, relative to the scene just outside it.

    ~1 means the outline is indistinguishable from the surrounding texture (no trace left).
    Unlike `score`, this stays ~1 on busy backgrounds, so it can tell a wrong shape from texture.
    """
    H, W = grays_full[0].shape
    x0, y0, x1, y1 = bbox(s, W, H, pad=14)
    cov = sparkle_coverage((y1 - y0, x1 - x0), s, x0, y0)
    band = _band(cov)
    star = np.where(cov > 0.01, 255, 0).astype(np.uint8)
    ring = ((im.dilate(star, 10) > 0) & (im.dilate(star, 3) == 0)).astype(np.float32)
    if band.sum() <= 0 or ring.sum() <= 0:
        return float("inf")
    band, ring = band / band.sum(), ring / ring.sum()
    on_band, on_ring = [], []
    for g in grays_full:
        inv = invert(g[y0:y1, x0:x1], cov, s.alpha)
        e = np.hypot(ndimage.sobel(inv, 1), ndimage.sobel(inv, 0))
        on_band.append(float((e * band).sum()))
        on_ring.append(float((e * ring).sum()))
    return float(np.median(on_band) / (np.median(on_ring) + 4.0))  # +4: sensor-noise floor
