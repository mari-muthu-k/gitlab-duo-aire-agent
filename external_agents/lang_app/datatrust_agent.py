"""
DataTrustAgent — evaluates dataset trustworthiness, quality, and compliance.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import (
    before_sleep_log, retry, retry_if_exception_type,
    stop_after_attempt, wait_exponential,
)

from .agent import Agent
from .tools.datatrust_tools import DATATRUST_TOOLS

from .ai_governor_agent import _executor, AIGovernorAgent

from config.settings import settings
from utils.file import read_file
from utils.json import safe_json_loads

logger = logging.getLogger(__name__)


class DataTrustAgent(Agent):
    """
    Evaluates a dataset URL across 4 dimensions:
      1. Origin credibility
      2. Data quality
      3. Compliance (GDPR / HIPAA / CCPA)
      4. Commercial usage restrictions
    """

    def __init__(self, chat_model: ChatGoogleGenerativeAI):
        self.chat_model = chat_model
        self._agent = None  # lazy — built on first use

    def _get_agent(self):
        if self._agent is None:
            system_prompt = self.load_system_prompt()
            self._agent = create_agent(
                model=self.chat_model,
                tools=DATATRUST_TOOLS,
                system_prompt=system_prompt,
            )
            logger.info("datatrust.agent.initialized")
        return self._agent

    def load_system_prompt(self) -> str:
        try:
            return read_file("prompts/datatrust.txt")
        except Exception as exc:
            raise RuntimeError(f"Failed to load DataTrust prompt: {exc}") from exc

    
    _extract_text = staticmethod(AIGovernorAgent._extract_text)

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
        messages  = result.get("messages", [])
        final_msg = next(
            (m for m in reversed(messages) if isinstance(m, AIMessage)),
            None,
        )
        if not final_msg:
            raise ValueError("DataTrust agent returned no AIMessage.")
        raw = self._extract_text(final_msg)
        return safe_json_loads(raw)

    def chat(self, payload: dict) -> dict:
        """Sync entry point — preserves original interface."""
        trace_id = str(uuid.uuid4())
        logger.info("datatrust.chat.start", extra={
            "trace_id":    trace_id,
            "dataset_url": payload.get("dataset_url", "unknown"),
        })
        try:
            result = self._sync_invoke(payload)
            logger.info("datatrust.chat.complete", extra={"trace_id": trace_id})
            return result
        except Exception as exc:
            logger.error("datatrust.chat.failed",
                         extra={"trace_id": trace_id, "error": str(exc)})
            raise

    async def achat(self, payload: dict) -> dict:
        """
        Async entry point — runs in the shared thread pool.
        Reuses _executor from ai_governor_agent (same pool, no new threads).
        """
        trace_id = str(uuid.uuid4())
        logger.info("datatrust.achat.start", extra={
            "trace_id":    trace_id,
            "dataset_url": payload.get("dataset_url", "unknown"),
        })
        loop = asyncio.get_event_loop()
        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(_executor, self._sync_invoke, payload),
                timeout=settings.agent_timeout_seconds,
            )
            logger.info("datatrust.achat.complete", extra={"trace_id": trace_id})
            return result
        except asyncio.TimeoutError:
            logger.error("datatrust.achat.timeout", extra={
                "trace_id": trace_id,
                "timeout":  settings.agent_timeout_seconds,
            })
            raise TimeoutError(
                f"DataTrust agent timed out after {settings.agent_timeout_seconds}s"
            )
        except Exception as exc:
            logger.error("datatrust.achat.failed",
                         extra={"trace_id": trace_id, "error": str(exc)})
            raise
