"""
Centralised settings — loaded from .env via pydantic-settings.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Gemini
    gemini_api_key: str = ""
    embedding_model: str = "models/gemini-embedding-001"
    generation_model: str = "gemini-3.5-flash-lite"

    # GCP / Firestore
    gcp_project_id: str = ""
    firestore_collection: str = "rag_documents"

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 100

    # Retrieval
    top_k: int = 5

    # Rate limiting (free tier: 15 RPM)
    embed_rpm_limit: int = 15
    gen_rpm_limit: int = 15

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

