"""Central settings, loaded from environment variables / .env.

Every knob that affects retrieval quality lives here, so an eval run can record
exactly which configuration produced which numbers.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLMs (OpenRouter speaks the OpenAI API, so any model id works) ---
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    fast_model: str = "anthropic/claude-haiku-5.5"  # routing, grading, rewriting
    answer_model: str = "anthropic/claude-sonnet-5.5"  # final answer generation
    judge_model: str = "anthropic/claude-sonnet-5.5"  # eval judge (ideally != answer_model, see judge.py)

    # --- Embeddings ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"  # 384-dim, fast on CPU
    model_cache_dir: Path = Path("data/models")  # fastembed defaults to /tmp, which is wiped on reboot

    # --- Qdrant ---
    # Use a URL for the Docker server, or ":memory:" / a local path for embedded mode.
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "cuad"

    # --- Chunking ---
    chunk_size: int = 1200  # characters (~250-300 tokens)
    chunk_overlap: int = 200

    # --- Retrieval ---
    top_k: int = 5

    # --- Paths ---
    data_dir: Path = Path("data")

    @property
    def eval_dir(self) -> Path:
        return Path("eval")

    @property
    def pdf_dir(self) -> Path:
        return self.data_dir / "cuad" / "pdfs"


@lru_cache
def get_settings() -> Settings:
    return Settings()
