import uuid
from datetime import datetime, timedelta, timezone
from enum import StrEnum

from sqlalchemy import BigInteger, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from .config import get_settings
from .db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def default_expiry() -> datetime:
    return utcnow() + timedelta(hours=get_settings().file_ttl_hours)


class Status(StrEnum):
    UPLOADED = "uploaded"
    DETECTING = "detecting"
    READY = "ready"
    NEEDS_REVIEW = "needs_review"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"
    EXPIRED = "expired"


DEFAULT_SETTINGS = {
    "model": "balanced",  # fast | balanced | studio
    "mask_padding": 6,  # px at source resolution
    "keep_audio": True,
    "match_resolution": True,  # legacy, ignored: without an upscale the output always keeps the source size
    "format": "source",  # source | mp4_h264 | mp4_hevc
    "enhance": "original",  # original | 720p | 1080p (AI upscale after cleaning)
    "upscaler": "fast",  # fast (light video model) | best (general model + detail blend)
    "restore_faces": False,  # GFPGAN on detected faces while upscaling (slow: ~0.7 s per face per frame)
    "detail": 0.5,  # upscaler detail strength 0 (smooth) .. 1 (keep fine texture)
}


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    filename: Mapped[str] = mapped_column(String(255))
    ext: Mapped[str] = mapped_column(String(8))
    status: Mapped[str] = mapped_column(String(20), default=Status.UPLOADED, index=True)
    stage: Mapped[str | None] = mapped_column(String(120))
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    error: Mapped[str | None] = mapped_column(Text)

    # Source metadata
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    fps: Mapped[float] = mapped_column(Float, default=0.0)
    duration: Mapped[float] = mapped_column(Float, default=0.0)
    frame_count: Mapped[int] = mapped_column(Integer, default=0)
    has_audio: Mapped[bool] = mapped_column(Boolean, default=False)
    audio_codec: Mapped[str | None] = mapped_column(String(32))
    video_codec: Mapped[str | None] = mapped_column(String(32))
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)

    # Detection: bbox, confidence, position, motion, opacity, presence, track, source
    detection: Mapped[dict | None] = mapped_column(JSONB)
    settings: Mapped[dict] = mapped_column(JSONB, default=lambda: dict(DEFAULT_SETTINGS))

    # Preview job
    preview_status: Mapped[str | None] = mapped_column(String(20))
    preview_progress: Mapped[float] = mapped_column(Float, default=0.0)
    preview_start: Mapped[float] = mapped_column(Float, default=0.0)
    preview_error: Mapped[str | None] = mapped_column(Text)

    # Result
    output_ext: Mapped[str | None] = mapped_column(String(8))
    output_width: Mapped[int | None] = mapped_column(Integer)
    output_height: Mapped[int | None] = mapped_column(Integer)
    output_size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    frames_cleaned: Mapped[int] = mapped_column(Integer, default=0)
    quality_score: Mapped[float | None] = mapped_column(Float)
    engine: Mapped[str | None] = mapped_column(Text)
    flagged_ranges: Mapped[list] = mapped_column(JSONB, default=list)
    credits_charged: Mapped[float] = mapped_column(Float, default=0.0)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=default_expiry)


class UsageEvent(Base):
    """Credit ledger. Positive = charge, negative = refund."""

    __tablename__ = "usage_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="SET NULL"), index=True
    )
    kind: Mapped[str] = mapped_column(String(20))  # charge | refund
    credits: Mapped[float] = mapped_column(Float)
    note: Mapped[str | None] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
