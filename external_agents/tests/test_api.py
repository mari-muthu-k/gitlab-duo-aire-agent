"""
All agent calls are mocked.
"""
from __future__ import annotations

import json
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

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
    "intended_use_compliance": "Low risk.",
    "human_review_required": False,
    "documentation_score": 0.90,
    "documentation_suggestion": "Good documentation.",
    "dependency_compliance_score": 0.90,
    "dependency_compliance_suggestion": "All permissive licenses.",
    "overall_compliance_score": 0.87,
    "overall_analysis": "Low risk, approved.",
    "overall_score": 0.87,
}

VALID_PAYLOAD = {
    "model_name":      "iris-v2",
    "datasource_file": ["https://www.kaggle.com/datasets/uciml/iris"],
    "documentation":   "LR classifier. Accuracy 97%. Limitations: Iris only.",
    "intended_use":    "Educational demo.",
    "dependency_data": ["https://pypi.org/project/torch/"],
}


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from main import app
    import lang_app as la

    mock_proxy = MagicMock()
    mock_proxy.achat = AsyncMock(return_value=VALID_REPORT)

    with patch.object(la, "ai_governor", mock_proxy):
        with TestClient(app) as c:
            yield c


# ── Health ────────────────────────────────────────────────────

class TestHealth:
    def test_health_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


# ── AI Governor endpoint ──────────────────────────────────────

class TestAIGovernorEndpoint:
    def test_valid_request_returns_200(self, client):
        r = client.post("/agents/aigovernor/evaluate", json=VALID_PAYLOAD)
        assert r.status_code == 200
        body = r.json()
        assert body["success"] is True
        assert body["report"]["overall_score"] == 0.87
        assert body["trace_id"] is not None

    def test_missing_model_name_returns_422(self, client):
        bad = dict(VALID_PAYLOAD)
        del bad["model_name"]
        r = client.post("/agents/aigovernor/evaluate", json=bad)
        assert r.status_code == 422

    def test_empty_datasource_returns_422(self, client):
        bad = dict(VALID_PAYLOAD, datasource_file=[])
        r = client.post("/agents/aigovernor/evaluate", json=bad)
        assert r.status_code == 422

    def test_agent_timeout_returns_504(self, client):
        import lang_app as la
        la.ai_governor.achat = AsyncMock(side_effect=TimeoutError("timed out"))
        r = client.post("/agents/aigovernor/evaluate", json=VALID_PAYLOAD)
        assert r.status_code == 504

    def test_agent_error_returns_502(self, client):
        import lang_app as la
        la.ai_governor.achat = AsyncMock(side_effect=RuntimeError("LLM error"))
        r = client.post("/agents/aigovernor/evaluate", json=VALID_PAYLOAD)
        assert r.status_code == 502

    def test_invalid_agent_output_returns_502(self, client):
        import lang_app as la
        la.ai_governor.achat = AsyncMock(return_value={"bad": "structure"})
        r = client.post("/agents/aigovernor/evaluate", json=VALID_PAYLOAD)
        assert r.status_code == 502

    def test_human_review_flag_preserved(self, client):
        import lang_app as la
        report_with_review = dict(VALID_REPORT, human_review_required=True)
        la.ai_governor.achat = AsyncMock(return_value=report_with_review)
        r = client.post("/agents/aigovernor/evaluate", json=VALID_PAYLOAD)
        assert r.status_code == 200
        assert r.json()["report"]["human_review_required"] is True


# ── DataTrust endpoint (mock) ─────────────────────────────────

class TestDataTrustEndpoint:
    def test_datatrust_evaluate_returns_200(self, client):
        r = client.post("/agents/datatrust/evaluate")
        assert r.status_code == 200
        body = r.json()
        assert body["overall_score"] > 0
        assert "classification" in body


# ── GitLab webhook ────────────────────────────────────────────

class TestGitLabWebhook:
    MR_PAYLOAD = {
        "object_kind": "merge_request",
        "object_attributes": {
            "action": "open",
            "iid": 42,
            "title": "Add new ML model",
            "description": "Trains on https://www.kaggle.com/datasets/uciml/iris",
        },
        "project": {"id": 123},
    }

    def test_mr_open_accepted(self, client):
        r = client.post(
            "/gitlab/webhook",
            json=self.MR_PAYLOAD,
            headers={"X-Gitlab-Event": "Merge Request Hook"},
        )
        assert r.status_code == 200
        assert r.json()["status"] == "accepted"

    def test_unsupported_event_ignored(self, client):
        r = client.post(
            "/gitlab/webhook",
            json={"object_kind": "push"},
            headers={"X-Gitlab-Event": "Push Hook"},
        )
        assert r.status_code == 200
        assert r.json()["status"] == "ignored"

    def test_missing_token_when_secret_set(self, client):
        with patch("config.settings.settings.gitlab_webhook_secret", "mysecret"):
            r = client.post(
                "/gitlab/webhook",
                json=self.MR_PAYLOAD,
                headers={"X-Gitlab-Event": "Merge Request Hook"},
                # no X-Gitlab-Token header
            )
        assert r.status_code == 401

    def test_wrong_token_returns_403(self, client):
        with patch("config.settings.settings.gitlab_webhook_secret", "mysecret"):
            r = client.post(
                "/gitlab/webhook",
                json=self.MR_PAYLOAD,
                headers={
                    "X-Gitlab-Event": "Merge Request Hook",
                    "X-Gitlab-Token": "wrongtoken",
                },
            )
        assert r.status_code == 403


# ══════════════════════════════════════════════════════════════
# MCP endpoint tests
# ══════════════════════════════════════════════════════════════

VALID_DATATRUST_REPORT = {
    "classification": "High Trust",
    "origins": ["kaggle.com"],
    "unknown_origins": [],
    "data_quality_issues": [],
    "data_quality_score": 0.90,
    "data_volume": 10000,
    "data_size": "500MB",
    "data_format": "CSV",
    "data_recency": "2024",
    "check_sum_available": True,
    "gdpr_compliance": True,
    "hippa_compliance": False,
    "ccpa_compliance": False,
    "compliance_notes": "GDPR signals found.",
    "credibility_score": 0.90,
    "commercial_use_restrictions": "License 'CC0' permits commercial use.",
    "overall_evaluation": "Highly trustworthy dataset from a reputable source.",
    "overall_score": 0.88,
}

DATATRUST_PAYLOAD = {
    "dataset_url": "https://www.kaggle.com/datasets/uciml/iris",
    "context": "Flower classification model.",
}


@pytest.fixture
def mcp_client():
    from fastapi.testclient import TestClient
    from main import app
    import lang_app as la

    mock_governor  = MagicMock()
    mock_governor.achat = AsyncMock(return_value=VALID_REPORT)

    mock_datatrust = MagicMock()
    mock_datatrust.achat = AsyncMock(return_value=VALID_DATATRUST_REPORT)

    with patch.object(la, "ai_governor", mock_governor), \
         patch.object(la, "data_trust",  mock_datatrust):
        with TestClient(app) as c:
            yield c


class TestMCPManifest:
    def test_returns_200(self, mcp_client):
        r = mcp_client.get("/mcp/tools")
        assert r.status_code == 200

    def test_contains_tools_list(self, mcp_client):
        body = mcp_client.get("/mcp/tools").json()
        assert "tools" in body
        assert len(body["tools"]) >= 6

    def test_all_expected_tools_present(self, mcp_client):
        names = [t["name"] for t in mcp_client.get("/mcp/tools").json()["tools"]]
        for expected in [
            "aire_aigovernor_evaluate",
            "aire_datatrust_evaluate",
            "aire_validate_dataset_origin",
            "aire_evaluate_data_quality",
            "aire_check_compliance_policy",
            "aire_verify_commercial_usage",
        ]:
            assert expected in names, f"Missing tool: {expected}"

    def test_each_tool_has_schema(self, mcp_client):
        for tool in mcp_client.get("/mcp/tools").json()["tools"]:
            assert "name"        in tool
            assert "description" in tool
            assert "inputSchema" in tool


class TestMCPEnvelope:
    def test_success_has_correct_shape(self, mcp_client):
        r = mcp_client.post("/mcp/tools/call", json={
            "tool":  "aire_aigovernor_evaluate",
            "input": VALID_PAYLOAD,
        })
        assert r.status_code == 200
        body = r.json()
        assert "content"  in body
        assert "isError"  in body
        assert "trace_id" in body
        assert body["isError"] is False
        assert body["content"][0]["type"] == "text"

    def test_result_is_valid_json(self, mcp_client):
        r = mcp_client.post("/mcp/tools/call", json={
            "tool":  "aire_aigovernor_evaluate",
            "input": VALID_PAYLOAD,
        })
        parsed = json.loads(r.json()["content"][0]["text"])
        assert isinstance(parsed, dict)

    def test_unknown_tool_returns_404(self, mcp_client):
        r = mcp_client.post("/mcp/tools/call", json={
            "tool":  "aire_nonexistent",
            "input": {},
        })
        assert r.status_code == 404

    def test_each_call_has_unique_trace_id(self, mcp_client):
        ids = {
            mcp_client.post("/mcp/tools/call", json={
                "tool": "aire_aigovernor_evaluate", "input": VALID_PAYLOAD,
            }).json()["trace_id"]
            for _ in range(3)
        }
        assert len(ids) == 3

    def test_agent_error_sets_is_error_true(self, mcp_client):
        import lang_app as la
        la.ai_governor.achat = AsyncMock(side_effect=RuntimeError("LLM failed"))
        r = mcp_client.post("/mcp/tools/call", json={
            "tool":  "aire_aigovernor_evaluate",
            "input": VALID_PAYLOAD,
        })
        assert r.status_code == 200
        body = r.json()
        assert body["isError"] is True
        assert "LLM failed" in body["content"][0]["text"]


class TestMCPAIGovernorTool:
    def test_returns_governance_report(self, mcp_client):
        r = mcp_client.post("/mcp/tools/call", json={
            "tool":  "aire_aigovernor_evaluate",
            "input": VALID_PAYLOAD,
        })
        result = json.loads(r.json()["content"][0]["text"])
        assert result["model_name"]    == "iris-v2"
        assert result["overall_score"] == 0.87
        assert "dataset_compliance" in result

    def test_invalid_input_returns_mcp_error(self, mcp_client):
        r = mcp_client.post("/mcp/tools/call", json={
            "tool":  "aire_aigovernor_evaluate",
            "input": {"model_name": "only-this"},   # missing required fields
        })
        assert r.status_code == 200
        assert r.json()["isError"] is True

    def test_timeout_sets_is_error_true(self, mcp_client):
        import lang_app as la
        la.ai_governor.achat = AsyncMock(side_effect=TimeoutError("timed out"))
        r = mcp_client.post("/mcp/tools/call", json={
            "tool":  "aire_aigovernor_evaluate",
            "input": VALID_PAYLOAD,
        })
        assert r.json()["isError"] is True

    def test_human_review_flag_preserved(self, mcp_client):
        import lang_app as la
        la.ai_governor.achat = AsyncMock(
            return_value=dict(VALID_REPORT, human_review_required=True)
        )
        r = mcp_client.post("/mcp/tools/call", json={
            "tool":  "aire_aigovernor_evaluate",
            "input": VALID_PAYLOAD,
        })
        result = json.loads(r.json()["content"][0]["text"])
        assert result["human_review_required"] is True


class TestMCPDataTrustTool:
    def test_returns_trust_report(self, mcp_client):
        r = mcp_client.post("/mcp/tools/call", json={
            "tool":  "aire_datatrust_evaluate",
            "input": DATATRUST_PAYLOAD,
        })
        assert r.status_code == 200
        result = json.loads(r.json()["content"][0]["text"])
        assert result["classification"] == "High Trust"
        assert result["overall_score"]  == 0.88

    def test_invalid_url_returns_mcp_error(self, mcp_client):
        r = mcp_client.post("/mcp/tools/call", json={
            "tool":  "aire_datatrust_evaluate",
            "input": {"dataset_url": "not-a-url"},
        })
        assert r.status_code == 200
        assert r.json()["isError"] is True

    def test_missing_dataset_url_returns_mcp_error(self, mcp_client):
        r = mcp_client.post("/mcp/tools/call", json={
            "tool":  "aire_datatrust_evaluate",
            "input": {},
        })
        assert r.status_code == 200
        assert r.json()["isError"] is True


class TestMCPSubTools:
    SUBTOOL_RESULT = {
        "status": "ok",
        "url": "https://www.kaggle.com/datasets/uciml/iris",
        "data": {
            "classification": "High Trust",
            "origins": ["Kaggle"],
            "unknown_origins": [],
            "domain_trust": "high",
            "credibility_score": 0.90,
        },
    }

    def _call(self, mcp_client, tool_name: str, result: dict):
        lc_name = tool_name.replace("aire_", "")
        with patch(f"lang_app.tools.datatrust_tools.{lc_name}") as mock_fn:
            mock_fn.invoke = MagicMock(return_value=result)
            return mcp_client.post("/mcp/tools/call", json={
                "tool":  tool_name,
                "input": {"dataset_url": "https://www.kaggle.com/datasets/uciml/iris"},
            })

    def test_validate_dataset_origin(self, mcp_client):
        r = self._call(mcp_client, "aire_validate_dataset_origin", self.SUBTOOL_RESULT)
        assert r.status_code == 200
        assert r.json()["isError"] is False

    def test_evaluate_data_quality(self, mcp_client):
        r = self._call(mcp_client, "aire_evaluate_data_quality", self.SUBTOOL_RESULT)
        assert r.status_code == 200

    def test_check_compliance_policy(self, mcp_client):
        r = self._call(mcp_client, "aire_check_compliance_policy", self.SUBTOOL_RESULT)
        assert r.status_code == 200

    def test_verify_commercial_usage(self, mcp_client):
        r = self._call(mcp_client, "aire_verify_commercial_usage", self.SUBTOOL_RESULT)
        assert r.status_code == 200

    def test_missing_dataset_url_returns_mcp_error(self, mcp_client):
        r = mcp_client.post("/mcp/tools/call", json={
            "tool":  "aire_validate_dataset_origin",
            "input": {},
        })
        assert r.status_code == 200
        assert r.json()["isError"] is True
