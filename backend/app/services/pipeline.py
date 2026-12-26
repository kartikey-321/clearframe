"""Background jobs: detection, preview and full clean.

Jobs run on a single worker thread (video work is CPU/memory heavy on an 8 GB
laptop), each with its own DB sessions. Progress is written back to Postgres and
polled by the frontend.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np

from ..config import get_settings
from ..db import session_scope
from ..models import Project, Status, utcnow
from . import credits, detect, enhance, inpaint, media, sparkle
from . import imaging as im

log = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="job")
PREVIEW_SECONDS = 5.0
REVIEW_CONFIDENCE = detect.REVIEW_CONFIDENCE
BROWSER_CODECS = {"h264", "vp8", "vp9", "av1"}
KEYFRAME_BATCH = 8


class Cancelled(Exception):
    """Raised inside a job when the user pressed Cancel."""


_cancel: dict[tuple[str, bool], threading.Event] = {}
_cancel_lock = threading.Lock()


def _cancel_event(project_id: str, preview: bool) -> threading.Event:
    with _cancel_lock:
        return _cancel.setdefault((project_id, preview), threading.Event())


def arm_cancel(project_id: str, preview: bool) -> None:
    """Called when a job is queued: forget any stale cancel request for it."""
    _cancel_event(project_id, preview).clear()


def request_cancel(project_id: str, preview: bool) -> None:
    """Ask a queued or running clean/preview job to stop at the next frame."""
    _cancel_event(project_id, preview).set()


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

    def __init__(self, project_id: str, field: str = "progress", cancel: threading.Event | None = None):
        self.id, self.field = project_id, field
        self.cancel = cancel
        self._last = 0.0

    def __call__(self, frac: float, stage: str | None = None) -> None:
        if self.cancel is not None and self.cancel.is_set():
            raise Cancelled()
        now = time.monotonic()
        if now - self._last < 0.5 and frac < 1.0 and stage is None:
            return
        self._last = now
        with session_scope() as db:
            p = db.get(Project, self.id)
            if p is None:
                return
            setattr(p, self.field, round(float(np.clip(frac, 0, 1)), 4))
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
        result = detect.detect(src, info, progress=_Progress(project_id))
        im.save_mask(out_dir / "mask.png", result.mask)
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
    field_name = "preview_progress" if job.preview else "progress"
    cancel = _cancel_event(job.project_id, job.preview)
    if cancel.is_set():  # cancelled while still queued
        _finish_cancelled(job)
        return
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
        stats = _clean(snap, job, _Progress(job.project_id, field_name, cancel))
    except Cancelled:
        log.info("%s for %s cancelled", "preview" if job.preview else "clean", job.project_id)
        _finish_cancelled(job)
        return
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
            p.preview_error = stats.warning  # finished, but e.g. Gemini fell back to LaMa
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


def _finish_cancelled(job: CleanJob) -> None:
    """Undo a cancelled job: refund it and put the project back to where it was before."""
    _cancel_event(job.project_id, job.preview).clear()
    with session_scope() as db:
        p = db.get(Project, job.project_id)
        if p is None:
            return
        if job.preview:
            p.preview_status, p.preview_progress, p.preview_error = None, 0.0, None
            return
        if job.charged:
            credits.refund(db, p.id, job.charged, "Refund: cancelled")
            p.credits_charged = max(0.0, p.credits_charged - job.charged)
        had_output = bool(p.output_ext) and (project_dir(p.id) / f"output.{p.output_ext}").exists()
        if had_output:
            p.status, p.progress = Status.DONE, 1.0
        else:
            confident = (p.detection or {}).get("confidence", 0) >= REVIEW_CONFIDENCE
            p.status, p.progress = (Status.READY if confident else Status.NEEDS_REVIEW), 0.0
        p.stage, p.error = None, None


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
    warning: str | None


def keyframe_plan(start: int, end: int, fps: float, model: str, flagged: list, use_gemini: bool) -> dict[int, str]:
    """frame index -> tier ('fast'|'balanced'|'studio') for frames that get a model fill."""
    if end <= start:
        return {}

    def engine(tier: str) -> str:
        return "gemini" if tier != "fast" and use_gemini else "lama"

    def step_for(tier: str, n: int) -> int:
        e = engine(tier)
        step = max(1, int(round(credits.KEYFRAME_INTERVAL[e][tier] * fps)))
        cap = credits.MAX_KEYFRAMES[e][tier]
        return int(np.ceil(n / cap)) if n / step > cap else step

    plan: dict[int, str] = {}
    for i in range(start, end, step_for(model, end - start)):
        plan[i] = model
    plan[end - 1] = model
    for a, b in flagged:
        a, b = max(start, int(a)), min(end, int(b) + 1)
        if a >= b:
            continue
        for i in range(a, b, step_for("studio", b - a)):
            plan[i] = "studio"
        plan[b - 1] = "studio"
    return plan


@dataclass
class _KeyframeStats:
    gemini_ok: int = 0
    lama: int = 0
    fallback: int = 0  # keyframes meant for Gemini that LaMa had to fill
    reasons: list[str] = field(default_factory=list)


def _fill_keyframes(batch, plan, mask_at, composer, lama, gemini, stats: _KeyframeStats) -> None:
    """Fill a batch of (idx, crop) keyframes; Gemini where configured, LaMa otherwise or as fallback."""
    cfg = get_settings()
    results: dict[int, np.ndarray | None] = {}
    want_gemini = [(i, c) for i, c in batch if gemini and plan[i] != "fast"]
    if want_gemini:
        with ThreadPoolExecutor(max_workers=cfg.gemini_concurrency) as pool:
            for (i, _), img in zip(want_gemini, pool.map(lambda ic: gemini[plan[ic[0]]].fill(ic[1], mask_at(ic[0])), want_gemini)):
                results[i] = img
                if img is not None:
                    stats.gemini_ok += 1
    for i, crop in batch:
        img = results.get(i)
        if img is None:
            if i in results:
                stats.fallback += 1
            img = lama.fill(crop, mask_at(i))
            stats.lama += 1
        composer.add_keyframe(i, img)
    if gemini:
        for g in gemini.values():
            reason = g.fatal_error or g.last_error
            if reason and reason not in stats.reasons:
                stats.reasons.append(reason)


def _clean(s: _Snapshot, job: CleanJob, progress: _Progress) -> _Stats:
    cfg = get_settings()
    out_dir = project_dir(s.id)
    src = out_dir / f"source.{s.ext}"
    W, H = s.width, s.height
    settings = {**s.settings}
    model = settings.get("model", "balanced")

    if job.preview:
        start = int(np.clip(round(job.preview_start * s.fps), 0, max(0, s.frame_count - 1)))
        end = min(s.frame_count, start + int(round(PREVIEW_SECONDS * s.fps)))
    else:
        start, end = 0, s.frame_count
    seek = (start / s.fps, (end - start) / s.fps) if job.preview else (None, None)

    star = sparkle.Sparkle.from_dict(s.detection.get("sparkle")) if s.detection.get("method") == "exact" else None
    if star is not None:
        # Flow sparkle: undo the overlay exactly, frame by frame. Nothing is inpainted.
        x0, y0, x1, y1 = sparkle.bbox(star, W, H)
        box = inpaint.Box(x0, y0, x1, y1)
        cov = sparkle.sparkle_coverage((box.h, box.w), star, x0, y0)
        rim = sparkle.seam(cov)
        chroma_cov = sparkle.chroma_coverage(cov, star.chroma_blur)
        star_mask = np.where(cov > 0.01, 255, 0).astype(np.uint8)

        def mask_at(i: int) -> np.ndarray:
            return star_mask

        def clean(idx: int, crop: np.ndarray, m: np.ndarray) -> np.ndarray:
            return sparkle.remove(crop, cov, star.alpha, rim, star.chroma_alpha, chroma_cov)

        engine, warning = "Exact overlay removal (reverse alpha blending, no AI fill)", None
        p_encode = 0.0
        # edge-survival scoring would punish real texture under the star; use the fit's outline residual
        # (~1.0 = outline indistinguishable from the scene, MAX_RESIDUAL = the acceptance limit)
        limit = sparkle.max_residual(star)
        fixed_quality = round(100 * float(np.clip(1 - 0.5 * max(0.0, star.residual - 1) / (limit - 1), 0, 1)), 1)
    else:
        base_mask = im.load_mask(out_dir / "mask.png")
        if base_mask is None or base_mask.shape != (H, W) or not base_mask.any():
            raise RuntimeError("No watermark mask: run auto-detect or draw one first")
        base_mask = im.dilate(base_mask, int(settings.get("mask_padding", 6)))
        track = s.detection.get("track")
        bx, by, bw, bh = im.bounding_rect(base_mask)
        box = inpaint.context_box((bx, by, bw, bh), track, W, H)
        mask_crop = base_mask[box.y0 : box.y1, box.x0 : box.x1]

        # region inside the crop that any (moving) mask position + feather can touch
        rx, ry, rw, rh = im.bounding_rect(mask_crop)
        if track:
            dxs, dys = [t[0] for t in track], [t[1] for t in track]
            rx, rw = rx + min(dxs), rw + max(dxs) - min(dxs)
            ry, rh = ry + min(dys), rh + max(dys) - min(dys)
        margin = 12
        region = inpaint.Box(max(0, rx - margin), max(0, ry - margin), min(box.w, rx + rw + margin), min(box.h, ry + rh + margin))

        def mask_at(i: int) -> np.ndarray:
            if not track:
                return mask_crop
            dx, dy = track[min(i, len(track) - 1)]
            return im.shift(mask_crop, dx, dy)

        # ---- engines
        lama = inpaint.LamaFiller.get(cfg.lama_model_path, cfg.lama_device, cfg.lama_max_side)
        gemini = None
        if cfg.use_gemini:
            gemini = {
                "balanced": inpaint.GeminiFiller(cfg.gemini_api_key, cfg.gemini_image_model),
                "studio": inpaint.GeminiFiller(cfg.gemini_api_key, cfg.gemini_studio_model),
            }

        # ---- pass A: model-filled keyframes, streamed from a cropped decode
        flagged = [] if job.preview else s.flagged
        plan = keyframe_plan(start, end, s.fps, model, flagged, gemini is not None)
        composer = inpaint.HybridInpainter((box.h, box.w), region, max(bw, bh) // 3 or 8, temporal=model != "fast")
        kstats = _KeyframeStats()
        progress(0.0, f"Inpainting {len(plan)} keyframes")
        batch: list[tuple[int, np.ndarray]] = []
        done = 0
        try:
            for k, crop in enumerate(media.iter_frames(src, W, H, start=seek[0], duration=seek[1], crop=(box.x0, box.y0, box.w, box.h))):
                idx = start + k
                if idx >= end:
                    break
                if idx in plan:
                    batch.append((idx, crop.copy()))
                if len(batch) >= KEYFRAME_BATCH:
                    _fill_keyframes(batch, plan, mask_at, composer, lama, gemini, kstats)
                    done += len(batch)
                    batch = []
                    progress(0.5 * done / max(1, len(plan)))
            if batch:
                _fill_keyframes(batch, plan, mask_at, composer, lama, gemini, kstats)
        finally:
            lama.release_cache()

        clean = composer.process
        engine, warning = _describe_engine(kstats, lama, gemini is not None)
        p_encode = 0.5
        fixed_quality = None

    # ---- optional AI upscale (runs on cleaned frames; the watermark path above is unchanged)
    enhancer = _Enhancer.create(W, H, settings)
    if enhancer:
        if enhancer.needs_compile(H, W):
            progress(p_encode, "Preparing the upscaler (first time for this video size)")
        enhancer.prepare(H, W)
        progress(p_encode)  # honours Cancel pressed while preparing
        engine += f" · {enhancer.label}"
        if enhancer.warning:
            warning = f"{warning}; {enhancer.warning}" if warning else enhancer.warning

    # ---- pass B: composite every frame and encode
    progress(p_encode, "Cleaning and upscaling frames" if enhancer else "Cleaning frames")
    container, codec_args = (
        ("mp4", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]) if job.preview else media.output_spec(s.ext, settings.get("format", "source"))
    )
    if enhancer:
        frame_size = out_size = enhancer.size
    elif job.preview:
        frame_size, out_size = (W, H), media.scaled_size(W, H, 1920)  # the in-editor preview caps at 1080p
    else:
        frame_size = out_size = (W, H)  # watermark removal alone never changes the resolution
    keep_audio = settings.get("keep_audio", True) and s.has_audio
    final = out_dir / ("preview.mp4" if job.preview else f"output.{container}")
    tmp = final.with_name(f".tmp_{final.name}")

    def open_writer(path: Path, size: tuple[int, int]) -> media.FrameWriter:
        return media.FrameWriter(
            path, width=size[0], height=size[1], fps=s.fps, container=container, codec_args=codec_args,
            audio_source=src if keep_audio else None, audio_codec=s.audio_codec,
            start=seek[0], duration=seek[1], out_size=size,
        )  # fmt: skip

    writer = open_writer(tmp, frame_size)
    # an upscaled full run also keeps a cleaned copy at the original size ("Other resolutions · Original")
    original_final = out_dir / f"output_original.{container}"
    original_tmp = original_final.with_name(f".tmp_{original_final.name}")
    original_writer = open_writer(original_tmp, (W, H)) if enhancer and not job.preview else None

    quality = _QualityMeter()
    n = max(1, end - start)
    frames = 0
    try:
        for k, frame in enumerate(media.iter_frames(src, W, H, start=seek[0], duration=seek[1])):
            idx = start + k
            if idx >= end:
                break
            frame = frame.copy()
            crop = frame[box.y0 : box.y1, box.x0 : box.x1]
            m = mask_at(idx)
            cleaned = clean(idx, crop, m)
            if k % 6 == 0:
                quality.sample(crop, cleaned, m)
            frame[box.y0 : box.y1, box.x0 : box.x1] = cleaned
            if original_writer:
                original_writer.write(frame)
            writer.write(enhancer.apply(frame) if enhancer else frame)
            frames += 1
            progress(p_encode + (0.98 - p_encode) * k / n)
        writer.close()
        if original_writer:
            original_writer.close()
    except Exception:
        for w in (writer, original_writer):
            if w:
                w.abort()
        tmp.unlink(missing_ok=True)
        original_tmp.unlink(missing_ok=True)
        raise
    finally:
        if enhancer:
            enhancer.release()

    if not job.preview:
        for pattern in ("output.*", "output_original.*", "export_*"):  # stale results and their exports
            for old in out_dir.glob(pattern):
                old.unlink()
        if original_writer:
            shutil.move(original_tmp, original_final)
    shutil.move(tmp, final)
    progress(1.0)
    score = quality.score() if fixed_quality is None else fixed_quality
    return _Stats(container, out_size, final.stat().st_size, frames, score, engine, warning)


class _Enhancer:
    """Per-job upscaling state: Real-ESRGAN to the target size, GFPGAN on faces if asked for."""

    def __init__(self, size: tuple[int, int], resolution: str, detail: float, faces: bool, variant: str = "fast"):
        cfg = get_settings()
        self.size = size
        self.detail = detail
        self.variant = variant if variant in enhance.VARIANTS else "fast"
        self.upscaler = enhance.Upscaler.get(cfg.models_dir, cfg.enhance_device, cfg.enhance_backend)
        self.faces: enhance.FaceRestorer | None = None
        self.track = enhance.FaceTrack()
        self.warning: str | None = None
        if faces:
            try:
                self.faces = enhance.FaceRestorer.get(cfg.models_dir, cfg.enhance_device)
            except Exception as exc:  # faces are a bonus; never fail the job over them
                log.warning("face restoration unavailable: %s", exc)
                self.warning = f"Face restoration skipped: {exc}"
        self.guard: enhance.SmallFaceGuard | None = None
        try:  # keeps small faces natural; needs only the face detector, not GFPGAN
            detector = enhance.FaceDetector.get(cfg.models_dir, cfg.enhance_device)
            self.guard = enhance.SmallFaceGuard(detector, skip_from=enhance.MIN_FACE_PX if self.faces else None)
        except Exception as exc:
            log.warning("small-face protection unavailable: %s", exc)
        model = "Real-ESRGAN fast" if self.variant == "fast" else "Real-ESRGAN best"
        self.label = f"{model} upscale to {resolution} ({size[0]}×{size[1]}, {self.upscaler.backend_label})"
        self.label += " + GFPGAN faces" if self.faces else ""

    @classmethod
    def create(cls, W: int, H: int, settings: dict) -> "_Enhancer | None":
        resolution = settings.get("enhance", "original")
        size = enhance.target_size(W, H, resolution)
        if size is None:
            return None
        return cls(size, resolution, float(settings.get("detail", 0.5)), bool(settings.get("restore_faces", False)),
                   settings.get("upscaler", "fast"))  # fmt: skip

    def needs_compile(self, h: int, w: int) -> bool:
        return self.upscaler.needs_compile(h, w, self.variant, self.detail)

    def prepare(self, h: int, w: int) -> None:
        self.upscaler.prepare(h, w, self.variant, self.detail)

    def apply(self, frame: np.ndarray) -> np.ndarray:
        if self.guard:
            self.guard.start(frame)  # face detection on the GPU while the Neural Engine upscales
        up = self.upscaler.upscale(frame, self.size[0], self.size[1], self.detail, self.variant)
        if self.faces:
            up = self.faces.restore(frame, up, self.track)
        return self.guard.apply(frame, up) if self.guard else up

    def release(self) -> None:
        if self.guard:
            self.guard.close()
        self.upscaler.release_cache()
        if self.faces:
            self.faces.release_cache()


def _describe_engine(k: _KeyframeStats, lama: inpaint.LamaFiller, used_gemini: bool) -> tuple[str, str | None]:
    lama_label = f"LaMa on {lama.device.type.upper()}"
    if not used_gemini or k.gemini_ok + k.fallback == 0:
        return f"{lama_label} · {k.lama} keyframes + temporal fill", None
    engine = f"Gemini · {k.gemini_ok} keyframes"
    if k.lama:
        engine += f", {lama_label} · {k.lama} keyframes"
    if not k.fallback:
        return engine + " + temporal fill", None
    reason = "; ".join(k.reasons) or "Gemini output unusable"
    return f"{engine} (fallback: {reason})", f"Gemini fell back to local LaMa for {k.fallback} keyframe(s): {reason}"


class _QualityMeter:
    """Heuristic 0-100 score: residual watermark edges + flicker inside the mask vs. its surroundings."""

    def __init__(self):
        self.residuals: list[float] = []
        self.flicker_in: list[float] = []
        self.flicker_ring: list[float] = []
        self._prev: np.ndarray | None = None

    def sample(self, before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> None:
        if not mask.any():
            return
        core = im.erode(mask, 1) > 0
        g0, g1 = im.gray(before), im.gray(after)
        e0, e1 = im.edges(g0), im.edges(g1)
        src_edges = (e0 & core).sum()
        if src_edges > 20:
            self.residuals.append(float((e0 & e1 & core).sum()) / float(src_edges))
        ring = (im.dilate(mask, 10) > 0) & (mask == 0)
        if self._prev is not None and self._prev.shape == g1.shape:
            d = np.abs(g1 - self._prev)
            self.flicker_in.append(float(d[mask > 0].mean()))
            if ring.any():
                self.flicker_ring.append(float(d[ring].mean()))
        self._prev = g1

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
