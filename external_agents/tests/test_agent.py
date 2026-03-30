"""
Unit tests for AIGovernorAgent — no real GCP calls.
All LLM responses are mocked.
"""
from __future__ import annotations

import json
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("MODEL_NAME", "gemini-2.5-flash")

VALID_REPORT = {
    "model_name": "iris-v2", "model_type": "Classification",
    "inference_type": "Batch",
    "dataset_compliance": {
        "classification": "High Trust", "compliance_notes": "ok",
        "compliance_score": 0.85, "license_results": "CC BY 4.0",
        "license_score": 0.85, "contains_pii": False,
        "contains_sensitive_data": False, "commercially_restricted": False,
        "overall_evaluation": "Trusted source.", "overall_score": 0.85,
    },
    "intended_use_compliance": "Low risk.", "human_review_required": False,
    "documentation_score": 0.90, "documentation_suggestion": "Good.",
    "dependency_compliance_score": 0.90, "dependency_compliance_suggestion": "ok",
    "overall_compliance_score": 0.87, "overall_analysis": "Low risk.",
    "overall_score": 0.87,
}

VALID_PAYLOAD = {
    "model_name": "iris-v2",
    "datasource_file": ["https://www.kaggle.com/datasets/uciml/iris"],
    "documentation": "LR classifier. Accuracy 97%.",
    "intended_use": "Educational.",
    "dependency_data": ["https://pypi.org/project/torch/"],
}


def _make_ai_message(content):
    """Build a minimal AIMessage mock."""
    from langchain_core.messages import AIMessage
    return AIMessage(content=content)


class TestAIGovernorAgent:

    def _build_agent(self) -> "AIGovernorAgent":
        from lang_app.ai_governor_agent import AIGovernorAgent
        mock_model = MagicMock()
        agent = AIGovernorAgent(chat_model=mock_model)
        return agent

    # ── _extract_text ─────────────────────────────────────────

    def test_extract_text_from_string_content(self):
        agent = self._build_agent()
        msg = _make_ai_message("hello")
        assert agent._extract_text(msg) == "hello"

    def test_extract_text_from_list_of_dicts(self):
        agent = self._build_agent()
        msg = _make_ai_message([{"type": "text", "text": "hello world"}])
        assert agent._extract_text(msg) == "hello world"

    def test_extract_text_from_mixed_list(self):
        agent = self._build_agent()
        msg = _make_ai_message(["part1 ", {"text": "part2"}])
        assert agent._extract_text(msg) == "part1 part2"

    # ── sync chat ─────────────────────────────────────────────

    def test_chat_returns_parsed_dict(self):
        agent = self._build_agent()
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": [_make_ai_message(json.dumps(VALID_REPORT))]
        }
        agent._agent = mock_agent
        result = agent.chat(VALID_PAYLOAD)
        assert result["overall_score"] == 0.87

    def test_chat_strips_json_fences(self):
        agent = self._build_agent()
        fenced = f"```json\n{json.dumps(VALID_REPORT)}\n```"
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": [_make_ai_message(fenced)]
        }
        agent._agent = mock_agent
        result = agent.chat(VALID_PAYLOAD)
        assert result["model_name"] == "iris-v2"

    def test_chat_raises_on_no_ai_message(self):
        agent = self._build_agent()
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {"messages": []}
        agent._agent = mock_agent
        with pytest.raises(Exception):
            agent.chat(VALID_PAYLOAD)

    def test_chat_raises_on_invalid_json(self):
        agent = self._build_agent()
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": [_make_ai_message("This is not JSON")]
        }
        agent._agent = mock_agent
        with pytest.raises(Exception):
            agent.chat(VALID_PAYLOAD)

    # ── async achat ───────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_achat_returns_dict(self):
        agent = self._build_agent()
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": [_make_ai_message(json.dumps(VALID_REPORT))]
        }
        agent._agent = mock_agent
        result = await agent.achat(VALID_PAYLOAD)
        assert result["overall_score"] == 0.87

    @pytest.mark.asyncio
    async def test_achat_raises_timeout(self):
        import asyncio
        agent = self._build_agent()

        # Make _sync_invoke sleep forever
        def slow(*args):
            import time; time.sleep(999)

        agent._sync_invoke = slow
        with patch("config.settings.settings.agent_timeout_seconds", 0.01):
            with pytest.raises(TimeoutError):
                await agent.achat(VALID_PAYLOAD)


# ── utils/json ────────────────────────────────────────────────

class TestSafeJsonLoads:
    def test_plain_json(self):
        from utils.json import safe_json_loads
        assert safe_json_loads('{"a": 1}') == {"a": 1}

    def test_json_with_fences(self):
        from utils.json import safe_json_loads
        assert safe_json_loads('```json\n{"a": 1}\n```') == {"a": 1}

    def test_json_embedded_in_text(self):
        from utils.json import safe_json_loads
        assert safe_json_loads('Here is the result: {"a": 1} done.') == {"a": 1}

    def test_invalid_raises(self):
        from utils.json import safe_json_loads
        with pytest.raises(Exception):
            safe_json_loads("not json at all")

    def test_empty_raises(self):
        from utils.json import safe_json_loads
        with pytest.raises(Exception):
            safe_json_loads("")
