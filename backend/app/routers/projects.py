from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Annotated

import numpy as np
import httpx
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import DEFAULT_SETTINGS, Project, Status
from ..schemas import FlagIn, LinkIn, PreviewIn, ProjectOut, SettingsIn
from ..services import credits, detect, fetch, imaging, media, pipeline

router = APIRouter(prefix="/api/projects", tags=["projects"])

ALLOWED_EXT = {"mp4", "mov", "webm"}
MAX_PIXELS = 4096 * 2304  # "up to 4K"
BUSY = {Status.DETECTING, Status.PROCESSING}
MIME = {"mp4": "video/mp4", "mov": "video/mp4", "webm": "video/webm"}  # mov served as mp4 so Chrome plays it

DB = Annotated[Session, Depends(get_db)]


def to_out(p: Project) -> ProjectOut:
    model = (p.settings or {}).get("model", "balanced")
    det = dict(p.detection) if p.detection else None
    if det:
        det.pop("track", None)
        det.pop("sparkle", None)
    return ProjectOut(
        **{k: getattr(p, k) for k in ProjectOut.model_fields if hasattr(p, k) and k not in {"detection", "estimate", "has_proxy"}},
        detection=det,
        has_proxy=(pipeline.project_dir(p.id) / "proxy.mp4").exists(),
        estimate={
            "credits": credits.cost(p.duration, model),
            "seconds": credits.estimate_seconds(p.width, p.height, p.frame_count, p.duration, model,
                                                exact=bool(det and det.get("method") == "exact")),  # fmt: skip
        },
    )


def get_project(db: Session, project_id: str) -> Project:
    p = db.get(Project, project_id)
    if p is None:
        raise HTTPException(404, "Project not found")
    return p


def require_files(p: Project) -> None:
    if p.status == Status.EXPIRED:
        raise HTTPException(410, "Files for this project were deleted after 24 hours")


# --------------------------------------------------------------------------- CRUD
@router.get("", response_model=list[ProjectOut])
def list_projects(db: DB, limit: int = 50, status: str | None = None):
    q = select(Project).order_by(Project.created_at.desc()).limit(min(limit, 200))
    if status:
        q = q.where(Project.status.in_(status.split(",")))
    return [to_out(p) for p in db.scalars(q)]


@router.post("", response_model=ProjectOut, status_code=201)
async def upload(db: DB, file: UploadFile = File(...)):
    name = Path(file.filename or "video").name
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in ALLOWED_EXT:
        raise HTTPException(415, "Only MP4, MOV or WebM files are supported")

    cfg = get_settings()
    pid = str(uuid.uuid4())
    out_dir = pipeline.project_dir(pid)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"source.{ext}"
    size = 0
    try:
        with dest.open("wb") as fh:
            while chunk := await file.read(4 * 1024 * 1024):
                size += len(chunk)
                if size > cfg.max_upload_bytes:
                    raise HTTPException(413, f"File is larger than {cfg.max_upload_mb} MB")
                fh.write(chunk)
    except HTTPException:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    return await _create_project(db, pid, dest, name, ext, size)


@router.post("/from-url", response_model=ProjectOut, status_code=201)
async def import_link(db: DB, body: LinkIn):
    """Download a video from a direct link (or public Google Drive link) and start detection."""
    cfg = get_settings()
    pid = str(uuid.uuid4())
    out_dir = pipeline.project_dir(pid)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        dest, name, ext, size = await fetch.download(body.url, out_dir, cfg.max_upload_bytes)
    except fetch.FetchError as exc:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise HTTPException(exc.status, exc.message) from exc
    except httpx.HTTPError as exc:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise HTTPException(400, f"Couldn't download the video: {exc.__class__.__name__}") from exc
    return await _create_project(db, pid, dest, name, ext, size)


async def _create_project(db: Session, pid: str, dest: Path, name: str, ext: str, size: int) -> ProjectOut:
    """Validate a saved source file, create the project row and queue detection."""
    out_dir = dest.parent
    try:
        try:
            info = await run_in_threadpool(media.probe, dest)
        except media.MediaError as exc:
            raise HTTPException(422, f"Could not read this video: {exc}") from exc
        if info.width * info.height > MAX_PIXELS:
            raise HTTPException(422, "Videos up to 4K are supported")
        if info.frame_count < 2:
            raise HTTPException(422, "Video is too short")
    except HTTPException:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise

    p = Project(
        id=pid, filename=name[:255], ext=ext, status=Status.UPLOADED, stage="Queued for detection",
        width=info.width, height=info.height, fps=info.fps, duration=info.duration,
        frame_count=info.frame_count, has_audio=info.has_audio, audio_codec=info.audio_codec,
        video_codec=info.video_codec, size_bytes=size, settings=dict(DEFAULT_SETTINGS),
    )  # fmt: skip
    db.add(p)
    db.commit()
    pipeline.submit(_thumbs_then_detect, pid)
    return to_out(p)


def _thumbs_then_detect(pid: str) -> None:
    from ..db import session_scope

    with session_scope() as db:
        p = db.get(Project, pid)
        src, duration = pipeline.source_path(p), p.duration
    try:
        media.make_thumbnails(src, pipeline.project_dir(pid), duration)
    except media.MediaError:
        pass  # thumbnails are cosmetic
    pipeline.run_detection(pid)


@router.get("/{project_id}", response_model=ProjectOut)
def read_project(project_id: str, db: DB):
    return to_out(get_project(db, project_id))


@router.patch("/{project_id}/settings", response_model=ProjectOut)
def update_settings(project_id: str, body: SettingsIn, db: DB):
    p = get_project(db, project_id)
    p.settings = {**(p.settings or DEFAULT_SETTINGS), **body.model_dump(exclude_none=True)}
    db.commit()
    return to_out(p)


@router.delete("/{project_id}", status_code=204)
def delete_project(project_id: str, db: DB):
    p = get_project(db, project_id)
    if p.status in BUSY:
        raise HTTPException(409, "Project is busy; wait for it to finish")
    shutil.rmtree(pipeline.project_dir(p.id), ignore_errors=True)
    db.delete(p)
    db.commit()


# --------------------------------------------------------------------------- detection & mask
@router.post("/{project_id}/detect", response_model=ProjectOut)
def redetect(project_id: str, db: DB):
    p = get_project(db, project_id)
    require_files(p)
    if p.status in BUSY:
        raise HTTPException(409, "Project is busy")
    p.status, p.stage, p.progress = Status.DETECTING, "Queued for detection", 0.0
    db.commit()
    pipeline.submit(pipeline.run_detection, p.id)
    return to_out(p)


@router.get("/{project_id}/mask")
def get_mask(project_id: str, db: DB):
    p = get_project(db, project_id)
    return _file(pipeline.project_dir(p.id) / "mask.png", "image/png", cache=False)


@router.put("/{project_id}/mask", response_model=ProjectOut)
async def put_mask(project_id: str, db: DB, file: UploadFile = File(...)):
    p = get_project(db, project_id)
    require_files(p)
    if p.status in BUSY:
        raise HTTPException(409, "Project is busy")
    img = imaging.decode_mask_png(await file.read())
    if img is None:
        raise HTTPException(422, "Mask must be a PNG image")
    if img.shape != (p.height, p.width):
        img = imaging.resize(img, p.width, p.height, nearest=True)
    mask = imaging.to_mask(img)
    imaging.save_mask(pipeline.project_dir(p.id) / "mask.png", mask)
    p.detection = detect.info_from_manual_mask(mask, p.detection, p.width, p.height)
    if p.status in (Status.READY, Status.NEEDS_REVIEW, Status.FAILED, Status.UPLOADED):
        p.status = Status.READY if mask.any() else Status.NEEDS_REVIEW
        p.error = None
    db.commit()
    return to_out(p)


# --------------------------------------------------------------------------- jobs
@router.post("/{project_id}/preview", response_model=ProjectOut)
def preview(project_id: str, body: PreviewIn, db: DB):
    p = get_project(db, project_id)
    require_files(p)
    if p.status in BUSY or p.preview_status == "processing":
        raise HTTPException(409, "Project is busy")
    if not p.detection:
        raise HTTPException(409, "Run detection first")
    start = min(body.start, max(0.0, p.duration - pipeline.PREVIEW_SECONDS))
    p.preview_status, p.preview_progress, p.preview_start, p.preview_error = "processing", 0.0, start, None
    db.commit()
    pipeline.submit(pipeline.run_clean, pipeline.CleanJob(p.id, preview=True, preview_start=start))
    return to_out(p)


@router.post("/{project_id}/process", response_model=ProjectOut)
def process(project_id: str, db: DB):
    p = get_project(db, project_id)
    require_files(p)
    if p.status in BUSY:
        raise HTTPException(409, "Project is busy")
    if not p.detection:
        raise HTTPException(409, "Run detection first")
    model = (p.settings or {}).get("model", "balanced")
    cost = credits.cost(p.duration, model)
    if credits.remaining(db) < cost:
        raise HTTPException(402, f"Not enough credits: this needs {cost} and you have {credits.remaining(db)} left this month")
    credits.charge(db, p.id, cost, f"{model} · {p.filename}")
    p.credits_charged = cost
    p.flagged_ranges = []
    p.status, p.stage, p.progress, p.error = Status.PROCESSING, "Queued", 0.0, None
    db.commit()
    pipeline.submit(pipeline.run_clean, pipeline.CleanJob(p.id, charged=cost))
    return to_out(p)


@router.post("/{project_id}/flag", response_model=ProjectOut)
def flag_frames(project_id: str, body: FlagIn, db: DB):
    """Re-run the flagged span with the Studio tier at no extra cost."""
    p = get_project(db, project_id)
    require_files(p)
    if p.status != Status.DONE:
        raise HTTPException(409, "Only finished videos can be flagged")
    a, b = sorted((body.start, body.end))
    fa = int(a * p.fps)
    fb = min(p.frame_count - 1, max(fa, int(np.ceil(b * p.fps))))
    p.flagged_ranges = [*(p.flagged_ranges or []), [fa, fb]]
    p.status, p.stage, p.progress, p.error = Status.PROCESSING, "Re-running flagged frames", 0.0, None
    db.commit()
    pipeline.submit(pipeline.run_clean, pipeline.CleanJob(p.id))
    return to_out(p)


# --------------------------------------------------------------------------- media files
def _file(path: Path, media_type: str, filename: str | None = None, cache: bool = True) -> FileResponse:
    if not path.exists():
        raise HTTPException(404, "File not found")
    headers = {"Cache-Control": "private, max-age=3600" if cache else "no-store"}
    if filename:
        return FileResponse(path, media_type=media_type, filename=filename, headers=headers)
    return FileResponse(path, media_type=media_type, headers=headers)


@router.get("/{project_id}/source")
def source(project_id: str, db: DB):
    p = get_project(db, project_id)
    require_files(p)
    proxy = pipeline.project_dir(p.id) / "proxy.mp4"
    if proxy.exists():
        return _file(proxy, "video/mp4")
    return _file(pipeline.source_path(p), MIME[p.ext])


@router.get("/{project_id}/output")
def output(project_id: str, db: DB, download: bool = False):
    p = get_project(db, project_id)
    require_files(p)
    if p.status != Status.DONE or not p.output_ext:
        raise HTTPException(404, "No cleaned video yet")
    stem = p.filename.rsplit(".", 1)[0]
    path = pipeline.project_dir(p.id) / f"output.{p.output_ext}"
    mime = "video/quicktime" if download and p.output_ext == "mov" else MIME[p.output_ext]
    return _file(path, mime, filename=f"{stem}_clean.{p.output_ext}" if download else None, cache=False)


@router.get("/{project_id}/preview.mp4")
def preview_file(project_id: str, db: DB):
    p = get_project(db, project_id)
    return _file(pipeline.project_dir(p.id) / "preview.mp4", "video/mp4", cache=False)


@router.get("/{project_id}/thumbnail")
def thumbnail(project_id: str, db: DB):
    p = get_project(db, project_id)
    return _file(pipeline.project_dir(p.id) / "thumb.jpg", "image/jpeg")


@router.get("/{project_id}/filmstrip/{index}")
def filmstrip(project_id: str, index: int, db: DB):
    p = get_project(db, project_id)
    if not 0 <= index < media.FILMSTRIP_COUNT:
        raise HTTPException(404, "Out of range")
    return _file(pipeline.project_dir(p.id) / f"filmstrip_{index + 1:02d}.jpg", "image/jpeg")
