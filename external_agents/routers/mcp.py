"""
routers/mcp.py  —  MCP (Model Context Protocol) server

Adds two endpoints on top of the existing FastAPI app:

  GET  /mcp/tools          →  tool manifest   (GitLab Duo discovers tools here)
  POST /mcp/tools/call     →  tool execution  (GitLab Duo invokes tools here)

All tool implementations delegate directly to the existing lang_app agents and
LangChain tools — zero business logic is duplicated here.
"""
from __future__ import annotations

import json
import logging
import uuid


from fastapi import APIRouter, HTTPException
from models.mcp import ToolCallRequest, MCPResponse, MCPContent


logger = logging.getLogger(__name__)

router = APIRouter()




# ── GET /mcp/tools — manifest ──────────────────────────────────────────────

@router.get("/tools", summary="MCP Tool Manifest")
def list_tools():
    """
    Discovery endpoint. GitLab Duo Agent Platform calls this once to learn
    what tools AIRE exposes and the input schema for each.
    """
    return {
        "tools": [
            # ── Compound agents ───────────────────────────────────────────
            {
                "name": "aire_aigovernor_evaluate",
                "description": (
                    "Run a full AI governance evaluation for a model repository. "
                    "Analyses dataset compliance, documentation quality, dependency "
                    "licences, and intended-use risk. Returns a structured governance "
                    "report with per-dimension scores and an overall compliance score (0–1)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "model_name": {
                            "type": "string",
                            "description": "Name / identifier of the AI model.",
                        },
                        "datasource_file": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of dataset URLs used for training.",
                            "minItems": 1,
                        },
                        "documentation": {
                            "type": "string",
                            "description": "Model documentation / README content.",
                        },
                        "intended_use": {
                            "type": "string",
                            "description": "Intended use case of the model.",
                        },
                        "dependency_data": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of dependency package URLs (e.g. PyPI).",
                        },
                    },
                    "required": [
                        "model_name", "datasource_file",
                        "documentation", "intended_use", "dependency_data",
                    ],
                },
            },
            {
                "name": "aire_datatrust_evaluate",
                "description": (
                    "Evaluate the trustworthiness, quality, and compliance of an AI "
                    "training dataset by URL. Runs four sequential checks: origin "
                    "credibility, data quality, GDPR/HIPAA/CCPA compliance, and "
                    "commercial-use restrictions. Returns a trust report with an "
                    "overall score (0–1) and classification (High / Medium / Low Trust)."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "dataset_url": {
                            "type": "string",
                            "description": "URL of the dataset to evaluate.",
                        },
                        "context": {
                            "type": "string",
                            "description": "Optional additional context about intended use.",
                        },
                    },
                    "required": ["dataset_url"],
                },
            },
            # ── Individual DataTrust sub-tools ────────────────────────────
            {
                "name": "aire_validate_dataset_origin",
                "description": (
                    "Check whether a dataset URL comes from a known trusted source "
                    "(Kaggle, HuggingFace, data.gov, etc.) and flag suspicious "
                    "file-sharing patterns. Returns credibility_score and origin lists."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {"dataset_url": {"type": "string"}},
                    "required": ["dataset_url"],
                },
            },
            {
                "name": "aire_evaluate_data_quality",
                "description": (
                    "Assess dataset quality signals: format, size, volume, recency, "
                    "checksum availability, and known quality issues. "
                    "Returns data_quality_score and an issue list."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {"dataset_url": {"type": "string"}},
                    "required": ["dataset_url"],
                },
            },
            {
                "name": "aire_check_compliance_policy",
                "description": (
                    "Scan a dataset page for GDPR, HIPAA, and CCPA compliance signals "
                    "and PII indicators. Returns compliance flags and a compliance_score."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {"dataset_url": {"type": "string"}},
                    "required": ["dataset_url"],
                },
            },
            {
                "name": "aire_verify_commercial_usage",
                "description": (
                    "Verify whether a dataset licence permits commercial use. "
                    "Returns licence name, commercially_restricted flag, and license_score."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {"dataset_url": {"type": "string"}},
                    "required": ["dataset_url"],
                },
            },
        ]
    }


# ── POST /mcp/tools/call — execution ───────────────────────────────────────

@router.post("/tools/call", response_model=MCPResponse, summary="Execute MCP Tool")
async def call_tool(request: ToolCallRequest):
    """
    Tool execution endpoint.
    GitLab Duo Agent Platform posts here to invoke an AIRE tool.
    Always returns an MCP content envelope {content, isError, trace_id}.
    """
    trace_id = str(uuid.uuid4())
    logger.info("mcp.tool_call.start",
                extra={"trace_id": trace_id, "tool": request.tool})
    try:
        result = await _dispatch(request.tool, request.input)
        logger.info("mcp.tool_call.success",
                    extra={"trace_id": trace_id, "tool": request.tool})
        return MCPResponse(
            content=[MCPContent(text=json.dumps(result, indent=2))],
            trace_id=trace_id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("mcp.tool_call.error",
                     extra={"trace_id": trace_id, "tool": request.tool, "error": str(exc)})
        return MCPResponse(
            content=[MCPContent(text=f"Tool execution failed: {exc}")],
            isError=True,
            trace_id=trace_id,
        )


# Dispatcher

async def _dispatch(tool: str, inp: dict) -> dict:
    """Route MCP tool name → existing agent / LangChain tool."""

    if tool == "aire_aigovernor_evaluate":
        return await _call_aigovernor(inp)

    if tool == "aire_datatrust_evaluate":
        return await _call_datatrust(inp)

    _subtool_map = {
        "aire_validate_dataset_origin": "validate_dataset_origin",
        "aire_evaluate_data_quality":   "evaluate_data_quality",
        "aire_check_compliance_policy": "check_compliance_policy",
        "aire_verify_commercial_usage": "verify_commercial_usage",
    }
    if tool in _subtool_map:
        return _call_datatrust_subtool(_subtool_map[tool], inp)

    raise HTTPException(status_code=404, detail=f"Unknown MCP tool: '{tool}'")


# ── Thin wrappers — delegate to existing agents ────────────────────────────

async def _call_aigovernor(inp: dict) -> dict:
    """
    Delegates to the existing AIGovernorAgent via the lazy proxy in lang_app.
    Uses the same achat() path as the REST router.
    """
    import lang_app as la
    from models.ai_governor import GovernanceRequest
    # Validate input with existing Pydantic model before sending to agent
    try:
        payload = GovernanceRequest(**inp).model_dump()
    except Exception as exc:
        raise ValueError(f"Invalid input: {exc}") from exc
    return await la.ai_governor.achat(payload)


async def _call_datatrust(inp: dict) -> dict:
    """
    Delegates to the existing DataTrustAgent via the lazy proxy in lang_app.
    Uses the same achat() path as the REST router.
    """
    import lang_app as la
    from models.dataset_evaluation import DataTrustRequest
    try:
        payload = DataTrustRequest(**inp).model_dump()
    except Exception as exc:
        raise ValueError(f"Invalid input: {exc}") from exc
    return await la.data_trust.achat(payload)


def _call_datatrust_subtool(tool_name: str, inp: dict) -> dict:
    """Calls an individual DataTrust LangChain tool directly by name."""
    from lang_app.tools.datatrust_tools import (
        validate_dataset_origin,
        evaluate_data_quality,
        check_compliance_policy,
        verify_commercial_usage,
    )
    _map = {
        "validate_dataset_origin": validate_dataset_origin,
        "evaluate_data_quality":   evaluate_data_quality,
        "check_compliance_policy": check_compliance_policy,
        "verify_commercial_usage": verify_commercial_usage,
    }
    url = inp.get("dataset_url", "").strip()
    if not url:
        raise ValueError("'dataset_url' is required")
    return _map[tool_name].invoke({"dataset_url": url})
