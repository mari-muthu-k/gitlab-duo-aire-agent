from __future__ import annotations
import logging
from functools import lru_cache
from langchain_google_genai import ChatGoogleGenerativeAI
from .ai_governor_agent import AIGovernorAgent
from .datatrust_agent import DataTrustAgent
from config.settings import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _build_chat_model() -> ChatGoogleGenerativeAI:
    """Single shared LLM instance for all agents."""
    logger.info("lang_app.llm.init", extra={"model": settings.model_name})
    return ChatGoogleGenerativeAI(
        model=settings.model_name,
        temperature=settings.gemini_temperature,
        max_retries=settings.gemini_max_retries,
        max_tokens=settings.gemini_max_tokens,
    )

@lru_cache(maxsize=1)
def get_ai_governor() -> AIGovernorAgent:
    """Singleton AI Governor agent."""
    return AIGovernorAgent(chat_model=_build_chat_model())

@lru_cache(maxsize=1)
def get_data_trust() -> DataTrustAgent:
    """Singleton DataTrust agent."""
    return DataTrustAgent(chat_model=_build_chat_model())


class _LazyProxy:
    """Delegates to a singleton getter on first use."""
    def __init__(self, getter):
        self._getter = getter

    def chat(self, payload: dict) -> dict:
        return self._getter().chat(payload)

    async def achat(self, payload: dict) -> dict:
        return await self._getter().achat(payload)


ai_governor = _LazyProxy(get_ai_governor)
data_trust  = _LazyProxy(get_data_trust)
