"""Monthly credit accounting and tier definitions for the single local user."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import UsageEvent

RATES = {"fast": 1.0, "balanced": 2.0, "studio": 5.0}  # credits per minute of video
UPSCALE_RATES = {"720p": 2.0, "1080p": 3.0}  # extra credits per minute for AI upscaling
# Real-ESRGAN on the Apple Neural Engine (Core ML), per *input* pixel, incl. tiling + resize (measured on M2)
UPSCALE_SEC_PER_PX = {"fast": 0.45e-6, "best": 0.75e-6}
FACE_SEC_PER_FRAME = 0.5  # face detection, plus GFPGAN (~0.7 s per face) when one is present (amortised)

# Seconds between model-filled keyframes, and a cap per job, per engine.
# Local LaMa is cheap enough to run densely; Gemini is rate-limited and billed per image.
KEYFRAME_INTERVAL = {
    "lama": {"fast": 1.0, "balanced": 0.5, "studio": 0.25},
    "gemini": {"fast": 1.0, "balanced": 2.0, "studio": 0.75},
}
MAX_KEYFRAMES = {
    "lama": {"fast": 60, "balanced": 120, "studio": 240},
    "gemini": {"fast": 60, "balanced": 24, "studio": 48},
}
LAMA_SECONDS = 1.2  # per keyframe crop on Apple-silicon GPU (MPS); ~5x slower on CPU
GEMINI_SECONDS = 8.0


def engine_for(model: str) -> str:
    """Fast is always local; Balanced/Studio follow INPAINT_ENGINE (gemini only if a key is set)."""
    return "gemini" if model != "fast" and get_settings().use_gemini else "lama"


def keyframe_count(duration: float, model: str, engine: str) -> int:
    return min(MAX_KEYFRAMES[engine][model], int(duration / KEYFRAME_INTERVAL[engine][model]) + 2)


def period_start(now: datetime | None = None) -> datetime:
    now = now or datetime.now(timezone.utc)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def used(db: Session) -> float:
    total = db.scalar(select(func.coalesce(func.sum(UsageEvent.credits), 0.0)).where(UsageEvent.created_at >= period_start()))
    return round(float(total or 0.0), 2)


def remaining(db: Session) -> float:
    return round(get_settings().monthly_credit_limit - used(db), 2)


def cost(duration_s: float, model: str) -> float:
    return round(duration_s / 60.0 * RATES.get(model, RATES["balanced"]), 2)


def upscale_cost(duration_s: float, target: tuple[int, int] | None, resolution: str) -> float:
    if target is None:
        return 0.0
    return round(duration_s / 60.0 * UPSCALE_RATES.get(resolution, 0.0), 2)


def upscale_seconds(width: int, height: int, frame_count: int, target: tuple[int, int] | None, faces: bool,
                    upscaler: str = "fast") -> float:  # fmt: skip
    if target is None:
        return 0.0
    per_frame = UPSCALE_SEC_PER_PX.get(upscaler, UPSCALE_SEC_PER_PX["fast"]) * width * height + 0.03 * (target[0] * target[1] / 1e6) + (FACE_SEC_PER_FRAME if faces else 0)
    return frame_count * per_frame


def estimate_seconds(width: int, height: int, frame_count: int, duration: float, model: str, exact: bool = False,
                     target: tuple[int, int] | None = None, faces: bool = False, upscaler: str = "fast") -> int:  # fmt: skip
    """Rough wall-clock estimate on an Apple-silicon laptop."""
    engine = engine_for(model)
    per_frame = 0.03 * (width * height / 1e6) + 0.03  # decode + composite + encode (measured on M2)
    extra = upscale_seconds(width, height, frame_count, target, faces, upscaler)
    if exact:  # Flow sparkle: reverse alpha blending, no model calls
        return max(3, int(round(frame_count * per_frame + extra)))
    keys = keyframe_count(duration, model, engine)
    if engine == "gemini":
        model_time = keys * GEMINI_SECONDS / max(1, get_settings().gemini_concurrency)
    else:
        model_time = keys * LAMA_SECONDS
    return max(3, int(round(frame_count * per_frame + model_time + extra)))


def charge(db: Session, project_id: str, credits: float, note: str) -> None:
    if credits > 0:
        db.add(UsageEvent(project_id=project_id, kind="charge", credits=credits, note=note))


def refund(db: Session, project_id: str, credits: float, note: str) -> None:
    if credits > 0:
        db.add(UsageEvent(project_id=project_id, kind="refund", credits=-credits, note=note))
