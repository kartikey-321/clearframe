from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..schemas import AccountOut
from ..services import credits

router = APIRouter(prefix="/api", tags=["account"])


@router.get("/account", response_model=AccountOut)
def account(db: Annotated[Session, Depends(get_db)]):
    cfg = get_settings()
    return AccountOut(
        credits_used=credits.used(db),
        credits_limit=cfg.monthly_credit_limit,
        period_start=credits.period_start(),
        gemini_enabled=cfg.gemini_enabled,
        gemini_model=cfg.gemini_image_model,
        file_ttl_hours=cfg.file_ttl_hours,
        max_upload_mb=cfg.max_upload_mb,
    )


@router.get("/health")
def health():
    return {"ok": True}
