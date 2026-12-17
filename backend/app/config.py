from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    database_url: str = "postgresql+psycopg://localhost:5433/clearframe"

    # Inpainting engine for Balanced/Studio: "lama" (local, default) or "gemini" (API).
    # Fast always uses local LaMa; Gemini failures fall back to LaMa.
    inpaint_engine: str = "lama"
    lama_model_path: Path = BACKEND_DIR / "models" / "big-lama.pt"
    lama_device: str = "auto"  # auto | mps | cpu
    lama_max_side: int = 768

    # Resolution enhancement (separate from watermark removal): Real-ESRGAN + optional GFPGAN faces
    models_dir: Path = BACKEND_DIR / "models"
    enhance_device: str = "auto"  # auto | mps | cpu (face restoration, and upscaling when not on Core ML)
    enhance_backend: str = "auto"  # auto (Core ML / Neural Engine on a Mac) | torch

    gemini_api_key: str = ""
    gemini_image_model: str = "gemini-2.5-flash-image"
    gemini_studio_model: str = "gemini-2.5-flash-image"
    gemini_concurrency: int = 4

    storage_dir: Path = BACKEND_DIR / "storage"
    monthly_credit_limit: float = 60.0
    max_upload_mb: int = 2048
    file_ttl_hours: int = 24
    cors_origins: str = "http://localhost:5173"

    @property
    def gemini_enabled(self) -> bool:
        return bool(self.gemini_api_key.strip())

    @property
    def use_gemini(self) -> bool:
        return self.inpaint_engine.strip().lower() == "gemini" and self.gemini_enabled

    @property
    def projects_dir(self) -> Path:
        path = self.storage_dir if self.storage_dir.is_absolute() else BACKEND_DIR / self.storage_dir
        return path / "projects"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
