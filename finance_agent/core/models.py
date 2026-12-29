"""LLM client factory for an OpenAI-compatible API."""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from finance_agent.config import Settings

logger = logging.getLogger(__name__)


def create_model(config: Settings, model_name: str | None = None) -> BaseChatModel:
    """Initialize a chat client from configuration and environment secrets."""
    if not config.llm_api_key:
        logger.warning("LLM_API_KEY is empty; model calls will fail until it is set")
    kwargs: dict = {
        "model": model_name or config.llm_model,
        "api_key": config.llm_api_key or "missing-key",
        "timeout": config.llm_timeout_seconds,
        "max_retries": config.llm_max_retries,
        "temperature": 0,
    }
    if config.llm_base_url:
        kwargs["base_url"] = config.llm_base_url
    return ChatOpenAI(**kwargs)
