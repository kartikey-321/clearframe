"""Background jobs: detection, preview and full clean.

Jobs run on a single worker thread (video work is CPU/memory heavy on an 8 GB
laptop), each with its own DB sessions. Progress is written back to Postgres and
polled by the frontend.
"""

from __future__ import annotations

import logging
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np

from ..config import get_settings
from ..db import session_scope
from ..models import Project, Status, utcnow
from . import credits, detect, inpaint, media

log = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="job")
PREVIEW_SECONDS = 5.0
REVIEW_CONFIDENCE = detect.REVIEW_CONFIDENCE
BROWSER_CODECS = {"h264", "vp8", "vp9", "av1"}


def submit(fn, *args) -> None:
    _executor.submit(_guard, fn, *args)


def _guard(fn, *args) -> None:
    try:
        fn(*args)
    except Exception:  # never let a job kill the worker thread
        log.exception("job %s crashed", fn.__name__)


def project_dir(project_id: str) -> Path:
    return get_settings().projects_dir / project_id


def source_path(p: Project) -> Path:
    return project_dir(p.id) / f"source.{p.ext}"


class _Progress:
    """Throttled progress writer."""

    def __init__(self, project_id: str, field: str = "progress", lo: float = 0.0, hi: float = 1.0):
        self.id, self.field, self.lo, self.hi = project_id, field, lo, hi
        self._last = 0.0

    def __call__(self, frac: float, stage: str | None = None) -> None:
        now = time.monotonic()
        if now - self._last < 0.5 and frac < 1.0 and stage is None:
            return
        self._last = now
        value = round(self.lo + (self.hi - self.lo) * float(np.clip(frac, 0, 1)), 4)
        with session_scope() as db:
            p = db.get(Project, self.id)
            if p is None:
                return
            setattr(p, self.field, value)
            if stage is not None and self.field == "progress":
                p.stage = stage


# --------------------------------------------------------------------------- detection
def run_detection(project_id: str) -> None:
    with session_scope() as db:
        p = db.get(Project, project_id)
        if p is None:
            return
        p.status, p.stage, p.progress, p.error = Status.DETECTING, "Locating the Flow mark", 0.0, None
        src = source_path(p)
        info = media.VideoInfo(p.width, p.height, p.fps, p.duration, p.frame_count, p.video_codec or "", p.has_audio, p.audio_codec)
        needs_proxy = (p.video_codec or "") not in BROWSER_CODECS
    try:
        out_dir = project_dir(project_id)
        if needs_proxy and not (out_dir / "proxy.mp4").exists():
            _make_proxy(src, out_dir / "proxy.mp4", info)
        progress = _Progress(project_id)
        result = detect.detect(src, info, progress=progress)
        cv2.imwrite(str(out_dir / "mask.png"), result.mask)
        with session_scope() as db:
            p = db.get(Project, project_id)
            p.detection = result.info
            p.status = Status.READY if result.info["confidence"] >= REVIEW_CONFIDENCE else Status.NEEDS_REVIEW
            p.stage, p.progress = None, 1.0
    except Exception as exc:
        log.exception("detection failed for %s", project_id)
        _fail(project_id, f"Detection failed: {exc}")


def _make_proxy(src: Path, dst: Path, info: media.VideoInfo) -> None:
    """Browser-playable H.264 copy for sources Chrome can't decode (ProRes, HEVC in some setups...)."""
    w, h = media.scaled_size(info.width, info.height, 1920)
    media._run([media.FFMPEG, "-v", "error", "-y", "-i", str(src), "-vf", f"scale={w}:{h}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-movflags", "+faststart", str(dst)])  # fmt: skip


# --------------------------------------------------------------------------- cleaning
@dataclass
class CleanJob:
    project_id: str
    preview: bool = False
    preview_start: float = 0.0
    charged: float = 0.0


def run_clean(job: CleanJob) -> None:
    field = "preview_progress" if job.preview else "progress"
    with session_scope() as db:
        p = db.get(Project, job.project_id)
        if p is None:
            return
        if job.preview:
            p.preview_status, p.preview_progress, p.preview_error = "processing", 0.0, None
        else:
            p.status, p.stage, p.progress, p.error = Status.PROCESSING, "Preparing", 0.0, None
        snap = _Snapshot.of(p)

    try:
        stats = _clean(snap, job, _Progress(job.project_id, field))
    except Exception as exc:
        log.exception("clean failed for %s", job.project_id)
        if job.preview:
            with session_scope() as db:
                p = db.get(Project, job.project_id)
                if p:
                    p.preview_status, p.preview_error = "failed", str(exc)[:500]
        else:
            _fail(job.project_id, f"Processing failed: {exc}", refund=job.charged)
        return

    with session_scope() as db:
        p = db.get(Project, job.project_id)
        if p is None:
            return
        if job.preview:
            p.preview_status, p.preview_progress, p.preview_start = "done", 1.0, job.preview_start
            # a finished preview that couldn't use Gemini carries the reason as a warning
            p.preview_error = stats.engine if stats.engine.startswith("opencv fallback") else None
        else:
            p.status, p.stage, p.progress = Status.DONE, None, 1.0
            p.output_ext = stats.ext
            p.output_width, p.output_height = stats.out_size
            p.output_size_bytes = stats.size_bytes
            p.frames_cleaned = stats.frames
            p.quality_score = stats.quality
            p.engine = stats.engine
            p.completed_at = utcnow()
            p.expires_at = utcnow() + timedelta(hours=get_settings().file_ttl_hours)


@dataclass
class _Snapshot:
    id: str
    ext: str
    width: int
    height: int
    fps: float
    duration: float
    frame_count: int
    has_audio: bool
    audio_codec: str | None
    detection: dict
    settings: dict
    flagged: list

    @classmethod
    def of(cls, p: Project) -> "_Snapshot":
        return cls(p.id, p.ext, p.width, p.height, p.fps, p.duration, p.frame_count, p.has_audio,
                   p.audio_codec, dict(p.detection or {}), dict(p.settings or {}), list(p.flagged_ranges or []))  # fmt: skip


@dataclass
class _Stats:
    ext: str
    out_size: tuple[int, int]
    size_bytes: int
    frames: int
    quality: float
    engine: str


def keyframe_plan(start: int, end: int, fps: float, model: str, flagged: list, gemini: bool) -> dict[int, str]:
    """frame index -> tier ('balanced'|'studio') for frames that get a Gemini fill."""
    if not gemini or end <= start:
        return {}
    plan: dict[int, str] = {}
    if model in credits.KEYFRAME_INTERVAL:
        step = max(1, int(round(credits.KEYFRAME_INTERVAL[model] * fps)))
        n = end - start
        if n / step > credits.MAX_KEYFRAMES[model]:
            step = int(np.ceil(n / credits.MAX_KEYFRAMES[model]))
        for i in range(start, end, step):
            plan[i] = model
        plan[end - 1] = model
    studio_step = max(1, int(round(credits.KEYFRAME_INTERVAL["studio"] * fps)))
    for a, b in flagged:
        a, b = max(start, int(a)), min(end, int(b) + 1)
        if a >= b:
            continue
        for i in range(a, b, studio_step):
            plan[i] = "studio"
        plan[b - 1] = "studio"
    return plan


def _clean(s: _Snapshot, job: CleanJob, progress: _Progress) -> _Stats:
    cfg = get_settings()
    out_dir = project_dir(s.id)
    src = out_dir / f"source.{s.ext}"
    W, H = s.width, s.height
    settings = {**s.settings}
    model = settings.get("model", "balanced")

    base_mask = cv2.imread(str(out_dir / "mask.png"), cv2.IMREAD_GRAYSCALE)
    if base_mask is None or base_mask.shape != (H, W) or not base_mask.any():
        raise RuntimeError("No watermark mask: run auto-detect or draw one first")
    pad = int(settings.get("mask_padding", 6))
    if pad > 0:
        base_mask = cv2.dilate(base_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))
    track = s.detection.get("track")
    bx, by, bw, bh = cv2.boundingRect(base_mask)
    box = inpaint.context_box((bx, by, bw, bh), track, W, H)
    mask_crop = base_mask[box.y0 : box.y1, box.x0 : box.x1]

    if job.preview:
        start = int(np.clip(round(job.preview_start * s.fps), 0, max(0, s.frame_count - 1)))
        end = min(s.frame_count, start + int(round(PREVIEW_SECONDS * s.fps)))
    else:
        start, end = 0, s.frame_count

    def mask_at(i: int) -> np.ndarray:
        if not track:
            return mask_crop
        dx, dy = track[min(i, len(track) - 1)]
        return inpaint.shifted(mask_crop, dx, dy)

    # ---- pass A: Gemini keyframes
    flagged = [] if job.preview else s.flagged
    plan = keyframe_plan(start, end, s.fps, model, flagged, cfg.gemini_enabled)
    keyframes: dict[int, np.ndarray] = {}
    engine = "opencv"
    if plan:
        progress(0.0, "Generating keyframe fills with Gemini")
        crops = media.read_frames_at(src, W, H, list(plan), crop=(box.x0, box.y0, box.w, box.h))
        fillers = {
            "balanced": inpaint.GeminiFiller(cfg.gemini_api_key, cfg.gemini_image_model),
            "studio": inpaint.GeminiFiller(cfg.gemini_api_key, cfg.gemini_studio_model),
        }
        done = 0

        def fill_one(i: int):
            return i, fillers[plan[i]].fill(crops[i], mask_at(i))

        with ThreadPoolExecutor(max_workers=cfg.gemini_concurrency) as pool:
            for i, img in pool.map(fill_one, [i for i in plan if i in crops]):
                done += 1
                if img is not None:
                    keyframes[i] = img
                progress(0.4 * done / len(plan))
        reason = next((f.fatal_error or f.last_error for f in fillers.values() if f.fatal_error or f.last_error), None)
        if keyframes:
            engine = f"gemini+temporal ({len(keyframes)}/{len(plan)} keyframes)"
            if len(keyframes) < len(plan) and reason:
                engine += f"; OpenCV for the rest: {reason}"
        else:
            engine = f"opencv fallback: {reason or 'Gemini unavailable'}"
            log.warning("No usable Gemini keyframes for %s, falling back to OpenCV (%s)", s.id, reason)
    elif model != "fast" and not cfg.gemini_enabled:
        engine = "opencv fallback: GEMINI_API_KEY is not set"
    pass_a = 0.4 if plan else 0.0

    # ---- pass B: every frame
    progress(pass_a, "Cleaning frames")
    composer = inpaint.HybridInpainter(keyframes, (box.w, box.h), max(bw, bh) // 3 or 8, temporal=model != "fast")
    container, codec_args = ("mp4", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]) if job.preview else media.output_spec(s.ext, settings.get("format", "source"))
    if job.preview or not settings.get("match_resolution", True):
        out_size = media.scaled_size(W, H, 1920)  # previews and "don't match" cap at 1080p
    else:
        out_size = (W, H)
    keep_audio = settings.get("keep_audio", True) and s.has_audio
    final = out_dir / ("preview.mp4" if job.preview else f"output.{container}")
    tmp = final.with_name(f".tmp_{final.name}")
    writer = media.FrameWriter(
        tmp, width=W, height=H, fps=s.fps, container=container, codec_args=codec_args,
        audio_source=src if keep_audio else None, audio_codec=s.audio_codec,
        start=start / s.fps if job.preview else None, duration=(end - start) / s.fps if job.preview else None,
        out_size=out_size,
    )  # fmt: skip

    quality = _QualityMeter()
    n = max(1, end - start)
    frames = 0
    try:
        stream = media.iter_frames(
            src, W, H,
            start=start / s.fps if job.preview else None,
            duration=(end - start) / s.fps if job.preview else None,
        )  # fmt: skip
        for k, frame in enumerate(stream):
            idx = start + k
            if idx >= end:
                break
            frame = frame.copy()
            crop = frame[box.y0 : box.y1, box.x0 : box.x1]
            m = mask_at(idx)
            cleaned = composer.process(idx, crop, m)
            if k % 6 == 0:
                quality.sample(crop, cleaned, m)
            frame[box.y0 : box.y1, box.x0 : box.x1] = cleaned
            writer.write(frame)
            frames += 1
            progress(pass_a + (0.98 - pass_a) * k / n)
        writer.close()
    except Exception:
        writer.abort()
        tmp.unlink(missing_ok=True)
        raise

    if not job.preview:
        for old in out_dir.glob("output.*"):
            old.unlink()
    shutil.move(tmp, final)
    progress(1.0)
    return _Stats(container, out_size, final.stat().st_size, frames, quality.score(), engine)


class _QualityMeter:
    """Heuristic 0-100 score: residual watermark edges + flicker inside the mask vs. its surroundings."""

    def __init__(self):
        self.residuals: list[float] = []
        self.flicker_in: list[float] = []
        self.flicker_ring: list[float] = []
        self._prev: tuple[np.ndarray, np.ndarray] | None = None

    def sample(self, before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> None:
        if not mask.any():
            return
        core = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
        g0 = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
        e0 = cv2.Canny(g0, 40, 120) > 0
        e1 = cv2.Canny(g1, 40, 120) > 0
        src_edges = (e0 & core).sum()
        if src_edges > 20:
            self.residuals.append(float((e0 & e1 & core).sum()) / float(src_edges))
        ring = (cv2.dilate(mask, np.ones((21, 21), np.uint8)) > 0) & (mask == 0)
        if self._prev is not None and self._prev[1].shape == g1.shape:
            d = np.abs(g1.astype(np.int16) - self._prev[1].astype(np.int16))
            self.flicker_in.append(float(d[mask > 0].mean()))
            if ring.any():
                self.flicker_ring.append(float(d[ring].mean()))
        self._prev = (g0, g1)

    def score(self) -> float:
        residual = float(np.mean(self.residuals)) if self.residuals else 0.0
        if self.flicker_in and self.flicker_ring:
            ratio = (np.mean(self.flicker_in) + 1.0) / (np.mean(self.flicker_ring) + 1.0)
        else:
            ratio = 1.0
        flicker_factor = float(np.clip(1.15 - 0.15 * ratio, 0.6, 1.0))
        return round(float(np.clip(100 * (1 - 0.7 * residual) * flicker_factor, 0, 100)), 1)


# --------------------------------------------------------------------------- housekeeping
def _fail(project_id: str, message: str, refund: float = 0.0) -> None:
    with session_scope() as db:
        p = db.get(Project, project_id)
        if p is None:
            return
        p.status, p.error, p.stage = Status.FAILED, message[:1000], None
        if refund:
            credits.refund(db, project_id, refund, "Refund: processing failed")
            p.credits_charged = max(0.0, p.credits_charged - refund)


def recover_interrupted() -> None:
    """Jobs don't survive a restart; mark them failed (and refund) so the UI isn't stuck."""
    with session_scope() as db:
        for p in db.query(Project).filter(Project.status.in_([Status.DETECTING, Status.PROCESSING, Status.UPLOADED])):
            if p.status == Status.PROCESSING and p.credits_charged:
                credits.refund(db, p.id, p.credits_charged, "Refund: server restarted")
                p.credits_charged = 0.0
            p.status, p.stage, p.error = Status.FAILED, None, "Interrupted by a server restart. Please re-run."
        for p in db.query(Project).filter(Project.preview_status == "processing"):
            p.preview_status, p.preview_error = "failed", "Interrupted by a server restart."


def purge_expired() -> int:
    """Delete media older than FILE_TTL_HOURS; keep the DB row as history."""
    count = 0
    with session_scope() as db:
        rows = db.query(Project).filter(Project.expires_at < utcnow(), Project.status != Status.EXPIRED).all()
        for p in rows:
            if p.status in (Status.PROCESSING, Status.DETECTING):
                continue
            shutil.rmtree(project_dir(p.id), ignore_errors=True)
            p.status, p.stage = Status.EXPIRED, None
            count += 1
    return count
