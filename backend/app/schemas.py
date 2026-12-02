from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Model = Literal["fast", "balanced", "studio"]
OutputFormat = Literal["source", "mp4_h264", "mp4_hevc"]


class SettingsIn(BaseModel):
    model: Model | None = None
    mask_padding: int | None = Field(default=None, ge=0, le=40)
    keep_audio: bool | None = None
    match_resolution: bool | None = None
    format: OutputFormat | None = None


class Estimate(BaseModel):
    credits: float
    seconds: int


class Detection(BaseModel):
    source: str
    method: str = "inpaint"  # "exact": Flow sparkle removed by reverse alpha blending
    bbox: list[int]
    confidence: float
    position: str
    motion: str
    opacity: float
    presence: str
    found_frames: int
    total_frames: int


class ProjectOut(BaseModel):
    id: str
    filename: str
    ext: str
    status: str
    stage: str | None
    progress: float
    error: str | None

    width: int
    height: int
    fps: float
    duration: float
    frame_count: int
    has_audio: bool
    size_bytes: int
    has_proxy: bool

    detection: Detection | None
    settings: dict
    estimate: Estimate

    preview_status: str | None
    preview_progress: float
    preview_start: float
    preview_error: str | None

    output_ext: str | None
    output_width: int | None
    output_height: int | None
    output_size_bytes: int | None
    frames_cleaned: int
    quality_score: float | None
    engine: str | None
    flagged_ranges: list
    credits_charged: float

    created_at: datetime
    completed_at: datetime | None
    expires_at: datetime


class LinkIn(BaseModel):
    url: str = Field(min_length=8, max_length=2048)


class PreviewIn(BaseModel):
    start: float = Field(ge=0)


class FlagIn(BaseModel):
    start: float = Field(ge=0, description="seconds")
    end: float = Field(ge=0, description="seconds")


class AccountOut(BaseModel):
    credits_used: float
    credits_limit: float
    period_start: datetime
    inpaint_engine: str  # "lama" | "gemini" (what Balanced/Studio actually use)
    lama_ready: bool
    gemini_enabled: bool
    gemini_model: str
    file_ttl_hours: int
    max_upload_mb: int


class UsageOut(BaseModel):
    id: int
    project_id: str | None
    project_name: str | None
    kind: str
    credits: float
    note: str | None
    created_at: datetime
