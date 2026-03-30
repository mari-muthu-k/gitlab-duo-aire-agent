from __future__ import annotations

import uuid
import logging
from fastapi import APIRouter, HTTPException, Request, status

from lang_app import ai_governor, data_trust
from models.ai_governor import (
    GovernanceRequest, GovernanceResponse, AiGovernorResponse,
)
from models.dataset_evaluation import (
    DataTrustRequest, DataTrustResponse, DatasetTrustEvaluateResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


# ══════════════════════════════════════════════════════════════
# DataTrust — evaluate a dataset's trustworthiness
# ══════════════════════════════════════════════════════════════

@router.post(
    "/datatrust/evaluate",
    response_model=DataTrustResponse,
    status_code=status.HTTP_200_OK,
    summary="Evaluate dataset trust, quality and compliance",
    tags=["datatrust"],
)
async def evaluate_dataset(
    payload: DataTrustRequest,
    request: Request,
) -> DataTrustResponse:
    """
    Runs a full DataTrust evaluation on the provided dataset URL.

    The agent will call all 4 tools in sequence:
    1. validate_dataset_origin    — credibility + origin lineage
    2. evaluate_data_quality      — format, size, recency, checksum
    3. check_compliance_policy    — GDPR / HIPAA / CCPA signals
    4. verify_commercial_usage    — license restrictions

    Returns a structured trust report with an overall_score.
    """
    trace_id = str(uuid.uuid4())
    logger.info("router.datatrust.evaluate", extra={
        "trace_id":    trace_id,
        "dataset_url": payload.dataset_url,
    })

    try:
        raw_result = await data_trust.achat(payload.model_dump())
    except TimeoutError as exc:
        logger.error("router.datatrust.timeout", extra={"trace_id": trace_id})
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error("router.datatrust.error", extra={
            "trace_id": trace_id, "error": str(exc)
        })
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"DataTrust agent error: {exc}",
        )

    try:
        report = DatasetTrustEvaluateResponse.model_validate(raw_result)
    except Exception as exc:
        logger.error("router.datatrust.validation_failed", extra={
            "trace_id": trace_id,
            "error":    str(exc),
            "raw":      str(raw_result)[:300],
        })
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Agent returned invalid structure: {exc}",
        )

    logger.info("router.datatrust.success", extra={
        "trace_id":      trace_id,
        "overall_score": report.OverallScore,
        "classification": report.Classification,
    })

    return DataTrustResponse(success=True, report=report, trace_id=trace_id)


# ══════════════════════════════════════════════════════════════
# AI Governor - evaluate AI governance compliance of a model + dataset
# ══════════════════════════════════════════════════════════════

@router.post(
    "/aigovernor/evaluate",
    response_model=GovernanceResponse,
    status_code=status.HTTP_200_OK,
    summary="Run AI governance compliance check",
    tags=["aigovernor"],
)
async def evaluate_governance(
    payload: GovernanceRequest,
    request: Request,
) -> GovernanceResponse:
    """
    Run a full AI governance check on the provided model + dataset + dependency metadata.

    The agent will:
    1. Check dataset URLs via cache-first tool calls
    2. Analyse documentation quality
    3. Check dependency licenses
    4. Score intended use risk
    5. Return a structured compliance report
    """
    trace_id = str(uuid.uuid4())
    logger.info("router.aigovernor.evaluate", extra={
        "trace_id":   trace_id,
        "model_name": payload.model_name,
    })

    try:
        raw_result = await ai_governor.achat(payload.model_dump())
    except TimeoutError as exc:
        logger.error("router.aigovernor.timeout", extra={"trace_id": trace_id})
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error("router.aigovernor.error", extra={
            "trace_id": trace_id, "error": str(exc)
        })
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Agent error: {exc}",
        )

    # Validate agent output through Pydantic
    try:
        report = AiGovernorResponse.model_validate(raw_result)
    except Exception as exc:
        logger.error("router.aigovernor.validation_failed", extra={
            "trace_id": trace_id, "error": str(exc), "raw": str(raw_result)[:300]
        })
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Agent returned invalid structure: {exc}",
        )

    logger.info("router.aigovernor.success", extra={
        "trace_id":      trace_id,
        "model_name":    report.ModelName,
        "overall_score": report.OverallScore,
        "human_review":  report.HumanReviewRequired,
    })

    return GovernanceResponse(success=True, report=report, trace_id=trace_id)
