import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .db import init_db
from .routers import account, projects
from .services import pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("clearframe")


async def _janitor() -> None:
    while True:
        try:
            n = await run_in_threadpool(pipeline.purge_expired)
            if n:
                log.info("purged media for %d expired project(s)", n)
        except Exception:
            log.exception("purge failed")
        await asyncio.sleep(15 * 60)


@asynccontextmanager
async def lifespan(_: FastAPI):
    cfg = get_settings()
    cfg.projects_dir.mkdir(parents=True, exist_ok=True)
    init_db()
    pipeline.recover_interrupted()
    if not cfg.gemini_enabled:
        log.warning("GEMINI_API_KEY is not set: Balanced/Studio will use the local OpenCV fallback")
    task = asyncio.create_task(_janitor())
    yield
    task.cancel()


app = FastAPI(title="Clearframe API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().cors_origins.split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(account.router)
app.include_router(projects.router)
