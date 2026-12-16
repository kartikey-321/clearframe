from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import Project, UsageEvent
from ..schemas import AccountOut, UsageOut
from ..services import credits, enhance

router = APIRouter(prefix="/api", tags=["account"])


@router.get("/account", response_model=AccountOut)
def account(db: Annotated[Session, Depends(get_db)]):
    cfg = get_settings()
    return AccountOut(
        credits_used=credits.used(db),
        credits_limit=cfg.monthly_credit_limit,
        period_start=credits.period_start(),
        inpaint_engine="gemini" if cfg.use_gemini else "lama",
        lama_ready=cfg.lama_model_path.exists(),
        enhance_ready=enhance.models_present(cfg.models_dir),
        faces_ready=enhance.models_present(cfg.models_dir, faces=True),
        gemini_enabled=cfg.gemini_enabled,
        gemini_model=cfg.gemini_image_model,
        file_ttl_hours=cfg.file_ttl_hours,
        max_upload_mb=cfg.max_upload_mb,
    )


@router.get("/usage", response_model=list[UsageOut])
def usage(db: Annotated[Session, Depends(get_db)], limit: int = 100):
    rows = db.execute(
        select(UsageEvent, Project.filename)
        .outerjoin(Project, Project.id == UsageEvent.project_id)
        .order_by(UsageEvent.created_at.desc())
        .limit(min(limit, 500))
    ).all()
    return [
        UsageOut(id=e.id, project_id=e.project_id, project_name=name, kind=e.kind, credits=e.credits, note=e.note, created_at=e.created_at)
        for e, name in rows
    ]


@router.get("/health")
def health():
    return {"ok": True}
