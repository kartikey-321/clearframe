"""Monthly credit accounting for the single local user."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import UsageEvent

RATES = {"fast": 1.0, "balanced": 2.0, "studio": 5.0}  # credits per minute of video
KEYFRAME_INTERVAL = {"balanced": 2.0, "studio": 0.75}  # seconds between Gemini keyframes
MAX_KEYFRAMES = {"balanced": 24, "studio": 48}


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


def estimate_seconds(width: int, height: int, frame_count: int, duration: float, model: str, gemini: bool) -> int:
    """Very rough wall-clock estimate on an Apple-silicon laptop."""
    megapixels = width * height / 1e6
    per_frame = 0.012 * megapixels + 0.02  # decode + inpaint crop + encode
    seconds = frame_count * per_frame
    if model != "fast" and gemini:
        keys = min(MAX_KEYFRAMES[model], int(duration / KEYFRAME_INTERVAL[model]) + 2)
        seconds += keys * 8 / max(1, get_settings().gemini_concurrency)
    return max(3, int(round(seconds)))


def charge(db: Session, project_id: str, credits: float, note: str) -> None:
    if credits > 0:
        db.add(UsageEvent(project_id=project_id, kind="charge", credits=credits, note=note))


def refund(db: Session, project_id: str, credits: float, note: str) -> None:
    if credits > 0:
        db.add(UsageEvent(project_id=project_id, kind="refund", credits=-credits, note=note))
