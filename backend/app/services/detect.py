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

import cv2
import numpy as np

from . import media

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


def _edges(gray: np.ndarray) -> np.ndarray:
    return cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 120) > 0


def _corner_prior(h: int, w: int) -> np.ndarray:
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = xs / w, ys / h
    sx, sy = 0.22, 0.22
    corners = {(1, 1): 1.0, (0, 1): 0.7, (1, 0): 0.6, (0, 0): 0.6}
    prior = np.full((h, w), 0.15, np.float32)
    for (cx, cy), weight in corners.items():
        d = np.exp(-(((nx - cx) / sx) ** 2 + ((ny - cy) / sy) ** 2))
        prior = np.maximum(prior, weight * d)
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
    kx, ky = max(3, aw // 60), max(3, ah // 90)
    closed = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    best, best_score = None, 0.0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 12 or w > aw * 0.5 or h > ah * 0.35 or w < 4 or h < 3:
            continue
        s = float(score[labels == i].sum())
        if s > best_score:
            best, best_score = i, s
    if best is None:
        return None
    x, y, w, h, _ = stats[best]
    # merge neighbouring components on the same text line (e.g. "Flow" + sparkle icon)
    for i in range(1, n):
        if i == best:
            continue
        x2, y2, w2, h2, area2 = stats[i]
        if area2 < 6:
            continue
        same_line = abs((y2 + h2 / 2) - (y + h / 2)) < max(h, h2) * 0.6
        gap = max(x2 - (x + w), x - (x2 + w2))
        if same_line and gap < max(h, h2) * 1.5 and float(score[labels == i].sum()) > best_score * 0.05:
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
    W, H = info.width, info.height
    aw, ah, scale = analysis_size(W, H)

    # ---- pass 1: sampled frames -> persistence map
    every = max(1, info.frame_count // SAMPLE_FRAMES)
    samples = [f.copy() for f in media.iter_frames(path, aw, ah, gray=True, select_every=every)][: SAMPLE_FRAMES * 2]
    if len(samples) < 2:
        raise media.MediaError("Video is too short to analyse")
    stack = np.stack(samples)
    persistence = np.mean([_edges(f) for f in samples], axis=0).astype(np.float32)
    median = np.median(stack, axis=0).astype(np.uint8)
    tophat = cv2.morphologyEx(median, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, aw // 40),) * 2))
    progress(0.25)

    prior = _corner_prior(ah, aw)
    candidate = persistence > PERSIST_THRESHOLD
    score = persistence * prior * (1.0 + tophat.astype(np.float32) / 40.0) * candidate
    picked = _pick_component(score, candidate, aw, ah)

    if picked is None:
        return _fallback(W, H, info.frame_count, aw, ah, scale)

    x, y, w, h, _ = picked
    m = max(2, h // 6)
    x0, y0 = max(0, x - m), max(0, y - m)
    x1, y1 = min(aw, x + w + m), min(ah, y + h + m)

    # mask at analysis res: persistent strokes inside the box, closed and slightly grown
    region = np.zeros((ah, aw), np.uint8)
    region[y0:y1, x0:x1] = (candidate[y0:y1, x0:x1] | (tophat[y0:y1, x0:x1] > 25) & (persistence[y0:y1, x0:x1] > 0.3)).astype(np.uint8) * 255
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    region = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    template = (persistence[y0:y1, x0:x1] > PERSIST_THRESHOLD).astype(np.float32)
    t_sum = max(1.0, float(template.sum()))

    # ---- pass 2: every frame -> presence + motion track
    sw = max(8, h // 2)
    wx0, wy0 = max(0, x0 - sw), max(0, y0 - sw)
    wx1, wy1 = min(aw, x1 + sw), min(ah, y1 + sw)
    presence: list[int] = []
    offsets: list[tuple[int, int] | None] = []
    dil = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    total = max(1, info.frame_count)
    for i, frame in enumerate(media.iter_frames(path, aw, ah, gray=True)):
        win = frame[wy0:wy1, wx0:wx1]
        e = cv2.dilate(_edges(win).astype(np.uint8), dil).astype(np.float32)
        if e.shape[0] < template.shape[0] or e.shape[1] < template.shape[1]:
            presence.append(0)
            offsets.append(None)
            continue
        res = cv2.matchTemplate(e, template, cv2.TM_CCORR_NORMED)
        _, _, _, (lx, ly) = cv2.minMaxLoc(res)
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

    mask = cv2.resize(region, (W, H), interpolation=cv2.INTER_LINEAR)
    mask = np.where(mask > 60, 255, 0).astype(np.uint8)
    bx, by, bw, bh = cv2.boundingRect(mask)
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


def _smooth_track(offsets: list[tuple[int, int] | None], scale: float) -> list[list[int]]:
    """Fill gaps with nearest known offset, median-smooth, convert to source px."""
    n = len(offsets)
    arr = np.zeros((n, 2), np.float32)
    known = [i for i, o in enumerate(offsets) if o is not None]
    for i in range(n):
        j = min(known, key=lambda k: abs(k - i))
        arr[i] = offsets[j]
    if n >= 5:
        for c in range(2):
            col = arr[:, c].copy()
            for i in range(n):
                arr[i, c] = np.median(col[max(0, i - 2) : i + 3])
    return [[int(round(dx * scale)), int(round(dy * scale))] for dx, dy in arr]


def _estimate_opacity(samples: list[np.ndarray], region: np.ndarray) -> float:
    """Rough alpha of a white overlay: (I - B) / (255 - B), with B inpainted background."""
    if not region.any():
        return 0.0
    grown = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    estimates = []
    for f in samples[:: max(1, len(samples) // 8)]:
        bg = cv2.inpaint(f, grown, 5, cv2.INPAINT_TELEA).astype(np.float32)
        fi = f.astype(np.float32)
        sel = (region > 0) & (255 - bg > 40) & (fi > bg + 6)
        if sel.sum() < 10:
            continue
        a = (fi[sel] - bg[sel]) / (255 - bg[sel])
        estimates.append(float(np.percentile(a, 75)))
    return round(float(np.clip(np.median(estimates), 0.05, 1.0)), 2) if estimates else 0.0


def _fallback(W: int, H: int, frames: int, aw: int, ah: int, scale: float) -> DetectionResult:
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
    bx, by, bw, bh = cv2.boundingRect(mask)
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
