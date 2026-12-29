"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from finance_agent.types import NonEmptyStr, TopK

PositiveInt = Annotated[int, Field(ge=1)]
PositiveFloat = Annotated[float, Field(gt=0.0)]
NonNegativeInt = Annotated[int, Field(ge=0)]


class Settings(BaseSettings):
    """Runtime configuration. Secrets come only from the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_model: NonEmptyStr = "gpt-4o-mini"
    llm_base_url: str | None = "https://api.openai.com/v1"
    llm_api_key: str = ""
    judge_model: str = ""
    embedding_model: NonEmptyStr = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    data_dir: Path = Path("data")
    index_dir: Path = Path("data/index")
    checkpoint_path: Path = Path("data/checkpoints.sqlite")
    documents_catalog: Path = Path("data/documents.json")
    benchmark_path: Path = Path("data/benchmark/ulta_financebench_63.jsonl")
    log_level: str = "INFO"
    llm_timeout_seconds: PositiveFloat = 60.0
    llm_max_retries: PositiveInt = 3
    max_agent_iterations: PositiveInt = 8
    max_tool_calls: PositiveInt = 12
    search_top_k: TopK = 8
    retrieval_candidates: TopK = 24
    max_concurrent_requests: PositiveInt = 4
    chunk_size: PositiveInt = 900
    chunk_overlap: NonNegativeInt = 150
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""

    @field_validator("llm_base_url", mode="before")
    @classmethod
    def empty_base_url_to_none(cls, value: object) -> object:
        if value == "":
            return None
        return value

    @property
    def resolved_judge_model(self) -> str:
        return self.judge_model or self.llm_model

    @property
    def pdf_dir(self) -> Path:
        return self.data_dir

    def ensure_directories(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
