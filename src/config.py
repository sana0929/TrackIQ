"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = DATA_DIR / "indexes"


class Settings(BaseSettings):
    """Runtime settings. Never hardcode secrets."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"
    database_url: str = "postgresql://postgres:postgres@localhost:5432/traceiq"
    demo_mode: bool = True

    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    semantic_weight: float = 0.55
    keyword_weight: float = 0.45
    retrieval_top_k: int = 5
    llm_timeout_seconds: float = 30.0
    weak_evidence_threshold: float = 0.22

    retrieval_confidence_weight: float = 0.40
    agreement_confidence_weight: float = 0.30
    llm_confidence_weight: float = 0.30

    faiss_index_path: Path = Field(default_factory=lambda: INDEX_DIR / "incidents.faiss")
    faiss_meta_path: Path = Field(default_factory=lambda: INDEX_DIR / "incidents_meta.json")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings so modules share one configuration."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    return Settings()
