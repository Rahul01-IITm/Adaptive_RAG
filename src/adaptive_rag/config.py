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
    top_k: int = 5  # chunks given to the LLM (the "context budget"; keep equal when comparing)
    retriever: str = "vector"  # vector | bm25 | sparse | hybrid | hybrid_qdrant (see retrieval/factory.py)
    sparse_model: str = "Qdrant/bm25"
    bm25_avg_len: float = 256.0  # fastembed BM25 avg doc length (tokens) for length normalization
    bm25_k1: float = 1.5  # rank_bm25 term-frequency saturation
    bm25_b: float = 0.75  # rank_bm25 length normalization strength (0 = none, 1 = full)
    fetch_k: int = 20  # candidates each retriever contributes before fusion
    # Reranking (Stage 4): first stage fetches rerank_fetch_k candidates, cross-encoder keeps top_k
    rerank: bool = False
    reranker_model: str = "BAAI/bge-reranker-base"  # or Xenova/ms-marco-MiniLM-L-6-v2 (13x smaller)
    rerank_fetch_k: int = 20
    rrf_k: int = 2  # RRF damping. Paper: 60, Qdrant default: 2; 2 won our sweep (tuned on eval set!)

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
