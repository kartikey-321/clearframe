"""Locate a static/near-static overlay watermark (e.g. the Google Flow mark).

Idea: an overlay keeps the same edges in every frame while the scene beneath it
changes. We sample frames, measure per-pixel edge persistence, weight it with a
corner prior (Flow puts its mark in a corner, usually bottom-right), and pick the
strongest persistent cluster. A second pass over every frame tracks the mark with
template matching to build the per-frame presence track and motion offsets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import imaging as im
from . import media, sparkle

ANALYSIS_WIDTH = 960
SAMPLE_FRAMES = 48
PERSIST_THRESHOLD = 0.5
PRESENCE_THRESHOLD = 0.45
REVIEW_CONFIDENCE = 0.6


@dataclass
class DetectionResult:
    mask: np.ndarray  # uint8 0/255 at source resolution
    info: dict


def analysis_size(width: int, height: int) -> tuple[int, int, float]:
    aw = min(ANALYSIS_WIDTH, width)
    ah = int(round(height * aw / width / 2) * 2)
    return aw, max(ah, 2), width / aw


def _corner_prior(h: int, w: int) -> np.ndarray:
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = xs / w, ys / h
    s = 0.22
    corners = {(1, 1): 1.0, (0, 1): 0.7, (1, 0): 0.6, (0, 0): 0.6}
    prior = np.full((h, w), 0.15, np.float32)
    for (cx, cy), weight in corners.items():
        prior = np.maximum(prior, weight * np.exp(-(((nx - cx) / s) ** 2 + ((ny - cy) / s) ** 2)))
    return prior


def position_label(cx: float, cy: float, w: int, h: int) -> str:
    col = "left" if cx < w / 3 else "right" if cx > 2 * w / 3 else ""
    row = "Top" if cy < h / 3 else "Bottom" if cy > 2 * h / 3 else ""
    if row and col:
        return f"{row}-{col}"
    if row:
        return row
    return col.capitalize() if col else "Center"


def _pick_component(score: np.ndarray, candidate: np.ndarray, aw: int, ah: int):
    closed = im.close_rect(candidate, max(3, aw // 60), max(3, ah // 90))
    labels, comps = im.connected_components(closed)
    scored = []
    for i, (x, y, w, h), area in comps:
        if area < 12 or w > aw * 0.5 or h > ah * 0.35 or w < 4 or h < 3:
            continue
        scored.append((float(score[labels == i].sum()), i, (x, y, w, h)))
    if not scored:
        return None
    best_score, best, (x, y, w, h) = max(scored)
    # merge neighbouring components on the same text line (e.g. "Flow" + sparkle icon)
    for s, i, (x2, y2, w2, h2) in scored:
        if i == best or s <= best_score * 0.05:
            continue
        same_line = abs((y2 + h2 / 2) - (y + h / 2)) < max(h, h2) * 0.6
        gap = max(x2 - (x + w), x - (x2 + w2))
        if same_line and gap < max(h, h2) * 1.5:
            nx0, ny0 = min(x, x2), min(y, y2)
            nx1, ny1 = max(x + w, x2 + w2), max(y + h, y2 + h2)
            x, y, w, h = nx0, ny0, nx1 - nx0, ny1 - ny0
    return int(x), int(y), int(w), int(h), best_score


def _ring(shape: tuple[int, int], x: int, y: int, w: int, h: int, pad: int) -> np.ndarray:
    ring = np.zeros(shape, bool)
    ring[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad] = True
    ring[y : y + h, x : x + w] = False
    return ring


def detect(path: Path, info: media.VideoInfo, progress=lambda p: None) -> DetectionResult:
    # The Flow / Veo sparkle has a known shape: fit it and remove it exactly (no inpainting).
    try:
        star = sparkle.fit(path, info)
    except Exception:  # never let the fast path break detection
        star = None
    if star is not None:
        progress(1.0)
        return _sparkle_result(star, info)
    progress(0.1)
    return _detect_generic(path, info, lambda p: progress(0.1 + 0.9 * p))


def _sparkle_result(star: sparkle.Sparkle, info: media.VideoInfo) -> DetectionResult:
    W, H, n = info.width, info.height, info.frame_count
    mask = sparkle.mask(star, W, H)
    bx, by, bw, bh = im.bounding_rect(mask)
    # gated at MIN_NCC, so this is >= REVIEW_CONFIDENCE; a clean fit / strong match pushes it up
    confidence = float(np.clip(REVIEW_CONFIDENCE + 0.4 * max(star.score, (star.ncc - sparkle.MIN_NCC) / 0.4), REVIEW_CONFIDENCE, 0.99))
    return DetectionResult(
        mask=mask,
        info={
            "source": "auto",
            "method": "exact",
            "sparkle": star.to_dict(),
            "bbox": [bx, by, bw, bh],
            "confidence": round(confidence, 3),
            "position": position_label(star.cx, star.cy, W, H),
            "motion": "Static",
            "opacity": round(star.alpha, 2),
            "presence": "1" * n,
            "found_frames": n,
            "total_frames": n,
            "track": None,
        },
    )


def _detect_generic(path: Path, info: media.VideoInfo, progress=lambda p: None) -> DetectionResult:
    W, H = info.width, info.height
    aw, ah, scale = analysis_size(W, H)

    # ---- pass 1: sampled frames -> persistence map
    every = max(1, info.frame_count // SAMPLE_FRAMES)
    samples = [f.astype(np.float32) for f in media.iter_frames(path, aw, ah, gray=True, select_every=every)][: SAMPLE_FRAMES * 2]
    if len(samples) < 2:
        raise media.MediaError("Video is too short to analyse")
    persistence = np.mean([im.edges(f) for f in samples], axis=0).astype(np.float32)
    median = np.median(np.stack(samples), axis=0)
    tophat = im.white_tophat(median, max(3, aw // 40))
    progress(0.25)

    candidate = persistence > PERSIST_THRESHOLD
    score = persistence * _corner_prior(ah, aw) * (1.0 + tophat / 40.0) * candidate
    picked = _pick_component(score, candidate, aw, ah)
    if picked is None:
        return _fallback(W, H, info.frame_count)

    x, y, w, h, _ = picked
    m = max(2, h // 6)
    x0, y0 = max(0, x - m), max(0, y - m)
    x1, y1 = min(aw, x + w + m), min(ah, y + h + m)

    # mask at analysis res: persistent strokes (+ bright persistent fill) inside the box, closed and grown
    box_sel = candidate[y0:y1, x0:x1] | ((tophat[y0:y1, x0:x1] > 25) & (persistence[y0:y1, x0:x1] > 0.3))
    region = np.zeros((ah, aw), np.uint8)
    region[y0:y1, x0:x1] = np.where(box_sel, 255, 0)
    region = np.where(im.close_rect(region > 0, 5, 5), 255, 0).astype(np.uint8)
    region = im.dilate(im.fill_holes(region), 1.5)

    template = (persistence[y0:y1, x0:x1] > PERSIST_THRESHOLD).astype(np.float32)
    t_sum = max(1.0, float(template.sum()))

    # ---- pass 2: every frame -> presence + motion track
    sw = max(8, h // 2)
    wx0, wy0 = max(0, x0 - sw), max(0, y0 - sw)
    wx1, wy1 = min(aw, x1 + sw), min(ah, y1 + sw)
    presence: list[int] = []
    offsets: list[tuple[int, int] | None] = []
    total = max(1, info.frame_count)
    for i, frame in enumerate(media.iter_frames(path, aw, ah, gray=True)):
        win = frame[wy0:wy1, wx0:wx1].astype(np.float32)
        e = im.dilate(np.where(im.edges(win), 255, 0).astype(np.uint8), 1).astype(np.float32) / 255.0
        if e.shape[0] < template.shape[0] or e.shape[1] < template.shape[1]:
            presence.append(0)
            offsets.append(None)
            continue
        _, (lx, ly) = im.match_template(e, template)
        patch = e[ly : ly + template.shape[0], lx : lx + template.shape[1]]
        overlap = float((patch * template).sum()) / t_sum
        found = overlap >= PRESENCE_THRESHOLD
        presence.append(1 if found else 0)
        offsets.append((lx + wx0 - x0, ly + wy0 - y0) if found else None)
        if i % 24 == 0:
            progress(0.25 + 0.7 * min(1.0, i / total))

    found_offsets = np.array([o for o in offsets if o is not None], np.float32)
    moving = bool(len(found_offsets) > 3 and found_offsets.std(axis=0).max() > 1.5)
    track = _smooth_track(offsets, scale) if moving else None

    # ---- confidence: persistent strokes vs surroundings, plus how often we found it
    ring = _ring((ah, aw), x0, y0, x1 - x0, y1 - y0, max(6, h))
    p_in = float(persistence[y0:y1, x0:x1][template > 0].mean()) if template.any() else 0.0
    p_ring = float(persistence[ring].mean()) if ring.any() else 0.0
    separation = float(np.clip((p_in - p_ring) / 0.5, 0, 1))
    presence_rate = sum(presence) / max(1, len(presence))
    confidence = round(0.55 * separation + 0.45 * presence_rate, 3)

    opacity = _estimate_opacity(samples, region)

    mask = im.fill_holes(im.to_mask(im.resize(region, W, H), 60))
    mask = refine_mask(path, info, mask, every)
    bx, by, bw, bh = im.bounding_rect(mask)
    progress(1.0)

    return DetectionResult(
        mask=mask,
        info={
            "source": "auto",
            "bbox": [bx, by, bw, bh],
            "confidence": confidence,
            "position": position_label(bx + bw / 2, by + bh / 2, W, H),
            "motion": "Moving" if moving else "Static",
            "opacity": opacity,
            "presence": "".join(map(str, presence)),
            "found_frames": int(sum(presence)),
            "total_frames": len(presence),
            "track": track,
        },
    )


def refine_mask(path: Path, info: media.VideoInfo, coarse: np.ndarray, every: int, max_frames: int = 32) -> np.ndarray:
    """Grow the coarse (edge-based) mask to every pixel the overlay actually changes.

    Edges only find outlines. An overlay also shifts the brightness of its solid fill and
    its soft anti-aliased rim by the same amount in every frame, while the scene beneath
    changes. So, at full resolution around the mark, compare each sampled frame with a
    smooth background estimated from beyond the mark and keep pixels whose median
    difference across frames is clearly non-zero.
    """
    W, H = info.width, info.height
    bx, by, bw, bh = im.bounding_rect(coarse)
    if bw == 0:
        return coarse
    reach = max(4, int(0.25 * max(bw, bh)) + 4)  # how far beyond the coarse mask the mark may extend
    pad = 3 * reach
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(W, bx + bw + pad), min(H, by + bh + pad)
    local = coarse[y0:y1, x0:x1]
    zone = im.dilate(local, reach)  # unknown area: the mark plus a margin; background comes from outside it

    diffs = []
    for f in media.iter_frames(path, W, H, gray=True, select_every=every, crop=(x0, y0, x1 - x0, y1 - y0)):
        f = f.astype(np.float32)
        bg = im.smooth_fill(f, zone, max(3.0, reach))
        diffs.append(f - bg)
        if len(diffs) >= max_frames:
            break
    if len(diffs) < 2:
        return coarse
    med = np.median(np.stack(diffs), axis=0)
    ring = (im.dilate(zone, reach) > 0) & (zone == 0)
    noise = float(np.median(np.abs(med[ring]))) if ring.any() else 1.0
    # the overlay's own strength: how much it shifts pixels inside the filled coarse mask
    strength = float(np.median(np.abs(med[local > 0]))) if (local > 0).any() else 0.0
    threshold = max(3.0, 4.0 * noise, 0.25 * strength)

    # only a thin rim beyond the detected shape may be added (anti-aliasing / soft edge),
    # so static scene detail next to the mark is never swallowed into the mask
    rim = max(2.0, 0.08 * max(bw, bh))
    evidence = (np.abs(med) > threshold) & (im.dilate(local, rim) > 0)
    grown = im.fill_holes(np.where(evidence | (local > 0), 255, 0).astype(np.uint8))
    # keep only pieces connected to the coarse mark (drops stray scene pixels in the margin)
    labels, comps = im.connected_components(grown > 0)
    keep = {i for i, _, _ in comps if (local[labels == i] > 0).any()}
    grown = np.where(np.isin(labels, list(keep)), 255, 0).astype(np.uint8)
    grown = im.dilate(grown, 1.5)  # cover the last anti-aliased pixel

    out = coarse.copy()
    out[y0:y1, x0:x1] = np.maximum(local, grown)
    return out


def _smooth_track(offsets: list[tuple[int, int] | None], scale: float) -> list[list[int]]:
    """Fill gaps with nearest known offset, median-smooth, convert to source px."""
    n = len(offsets)
    arr = np.zeros((n, 2), np.float32)
    known = [i for i, o in enumerate(offsets) if o is not None]
    for i in range(n):
        arr[i] = offsets[min(known, key=lambda k: abs(k - i))]
    if n >= 5:
        for c in range(2):
            col = arr[:, c].copy()
            for i in range(n):
                arr[i, c] = np.median(col[max(0, i - 2) : i + 3])
    return [[int(round(dx * scale)), int(round(dy * scale))] for dx, dy in arr]


def _estimate_opacity(samples: list[np.ndarray], region: np.ndarray) -> float:
    """Rough alpha of a white overlay: (I - B) / (255 - B), with B a smooth background estimate."""
    if not region.any():
        return 0.0
    grown = im.dilate(region, 3)
    sigma = max(3.0, im.bounding_rect(region)[3] / 2)
    estimates = []
    for f in samples[:: max(1, len(samples) // 8)]:
        bg = im.smooth_fill(f, grown, sigma)
        sel = (region > 0) & (255 - bg > 40) & (f > bg + 6)
        if sel.sum() < 10:
            continue
        a = (f[sel] - bg[sel]) / (255 - bg[sel])
        estimates.append(float(np.percentile(a, 75)))
    return round(float(np.clip(np.median(estimates), 0.05, 1.0)), 2) if estimates else 0.0


def _fallback(W: int, H: int, frames: int) -> DetectionResult:
    """Nothing persistent found: propose the usual Flow mark spot so the user can adjust."""
    bw, bh = int(W * 0.13), int(H * 0.07)
    bx, by = W - bw - int(W * 0.025), H - bh - int(H * 0.04)
    mask = np.zeros((H, W), np.uint8)
    mask[by : by + bh, bx : bx + bw] = 255
    return DetectionResult(
        mask=mask,
        info={
            "source": "fallback",
            "bbox": [bx, by, bw, bh],
            "confidence": 0.2,
            "position": "Bottom-right",
            "motion": "Static",
            "opacity": 0.0,
            "presence": "0" * frames,
            "found_frames": 0,
            "total_frames": frames,
            "track": None,
        },
    )


def info_from_manual_mask(mask: np.ndarray, previous: dict | None, W: int, H: int) -> dict:
    bx, by, bw, bh = im.bounding_rect(mask)
    total = (previous or {}).get("total_frames", 0)
    return {
        "source": "manual",
        "bbox": [bx, by, bw, bh],
        "confidence": 1.0 if mask.any() else 0.0,
        "position": position_label(bx + bw / 2, by + bh / 2, W, H) if mask.any() else "—",
        "motion": "Static",
        "opacity": (previous or {}).get("opacity", 0.0),
        "presence": (previous or {}).get("presence", "1" * total),
        "found_frames": (previous or {}).get("found_frames", total),
        "total_frames": total,
        "track": None,
    }
