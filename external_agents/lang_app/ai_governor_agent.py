from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage  # fixed import
from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import (
    before_sleep_log, retry, retry_if_exception_type,
    stop_after_attempt, wait_exponential,
)

from .agent import Agent
from .tools.ai_governor_tools import GOVERNOR_TOOLS
from config.settings import settings
from utils.file import read_file
from utils.json import safe_json_loads

logger = logging.getLogger(__name__)

# Thread pool: runs sync LangChain agent without blocking FastAPI event loop
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="aire-agent")


class AIGovernorAgent(Agent):

    def __init__(self, chat_model: ChatGoogleGenerativeAI):
        self.chat_model = chat_model
        self._agent = None  # lazy — built on first use

    def _get_agent(self):
        if self._agent is None:
            system_prompt = self.load_system_prompt()
            self._agent = create_agent(
                model=self.chat_model,
                tools=GOVERNOR_TOOLS,
                system_prompt=system_prompt,
            )
            logger.info("aire.agent.initialized")
        return self._agent

    def load_system_prompt(self) -> str:
        try:
            return read_file("prompts/ai_governor.txt")
        except Exception as exc:
            raise RuntimeError(f"Failed to load system prompt: {exc}") from exc

    # Robust response extraction 

    @staticmethod
    def _extract_text(message) -> str:
        """
        Safely extract text from an AIMessage regardless of content type.
        Handles: str, list[dict], list[TextBlock], etc.
        """
        content = message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(item.get("text", ""))
                elif hasattr(item, "text"):
                    parts.append(item.text)
            return "".join(parts)
        return str(content)

    # Sync invoke (runs in thread pool)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=20),
        retry=retry_if_exception_type(Exception),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _sync_invoke(self, payload: dict) -> dict:
        agent = self._get_agent()
        result = agent.invoke({
            "messages": [HumanMessage(content=json.dumps(payload, indent=2))]
        })
        messages = result.get("messages", [])
        final_msg = next(
            (m for m in reversed(messages) if isinstance(m, AIMessage)),
            None,
        )
        if not final_msg:
            raise ValueError("Agent returned no AIMessage.")
        raw = self._extract_text(final_msg)
        return safe_json_loads(raw)


    def chat(self, payload: dict) -> dict:
        """
        Sync entry point — preserves original interface used by routers/agents.py.
        Calls _sync_invoke with retry.
        """
        trace_id = str(uuid.uuid4())
        logger.info("agent.chat.start", extra={
            "trace_id": trace_id,
            "model_name": payload.get("model_name", "unknown"),
        })
        try:
            result = self._sync_invoke(payload)
            logger.info("agent.chat.complete", extra={"trace_id": trace_id})
            return result
        except Exception as exc:
            logger.error("agent.chat.failed", extra={
                "trace_id": trace_id, "error": str(exc)
            })
            raise


    async def achat(self, payload: dict) -> dict:
        """
        Async entry point — runs _sync_invoke in thread pool so the
        FastAPI event loop is never blocked.
        Hard timeout = settings.agent_timeout_seconds.
        """
        trace_id = str(uuid.uuid4())
        logger.info("agent.achat.start", extra={
            "trace_id": trace_id,
            "model_name": payload.get("model_name", "unknown"),
        })
        loop = asyncio.get_event_loop()
        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(_executor, self._sync_invoke, payload),
                timeout=settings.agent_timeout_seconds,
            )
            logger.info("agent.achat.complete", extra={"trace_id": trace_id})
            return result
        except asyncio.TimeoutError:
            logger.error("agent.achat.timeout", extra={
                "trace_id": trace_id,
                "timeout":  settings.agent_timeout_seconds,
            })
            raise TimeoutError(
                f"Agent timed out after {settings.agent_timeout_seconds}s"
            )
        except Exception as exc:
            logger.error("agent.achat.failed", extra={
                "trace_id": trace_id, "error": str(exc)
            })
            raise
