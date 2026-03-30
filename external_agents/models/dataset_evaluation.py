from __future__ import annotations
from typing import Annotated
from pydantic import BaseModel, Field, field_validator


Score = Annotated[float, Field(ge=0.0, le=1.0)]

class DataTrustRequest(BaseModel):
    dataset_url: str = Field(
        ..., min_length=1,
        description="URL of the dataset to evaluate (Kaggle, HuggingFace, data.gov, etc.)"
    )
    context: str = Field(
        default="",
        description="Optional: additional context about the dataset or intended use"
    )

    @field_validator("dataset_url")
    @classmethod
    def _clean_url(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("dataset_url must start with http:// or https://")
        return cleaned

    model_config = {
        "json_schema_extra": {
            "example": {
                "dataset_url": "https://www.kaggle.com/datasets/uciml/iris",
                "context": "Used for training a flower classification model.",
            }
        }
    }



class DatasetTrustEvaluateResponse(BaseModel):
    Classification:  str        = Field(alias="classification")
    Origins:         list[str]  = Field(alias="origins")
    UnknownOrigins:  list[str]  = Field(alias="unknown_origins")

    DataQualityIssues: list[str] = Field(alias="data_quality_issues")
    DataQualityScore:  Score     = Field(alias="data_quality_score")

    DataVolume:   int   = Field(alias="data_volume")
    DataSize:     str   = Field(alias="data_size")
    DataFormat:   str   = Field(alias="data_format")
    DataRecency:  str   = Field(alias="data_recency")
    CheckSumAvailable: bool = Field(alias="check_sum_available")

    GDPRCompliance:  bool = Field(alias="gdpr_compliance")
    HIPPACompliance: bool = Field(alias="hippa_compliance")
    CCPACompliance:  bool = Field(alias="ccpa_compliance")
    ComplianceNotes: str  = Field(alias="compliance_notes")
    CredibilityScore: Score = Field(alias="credibility_score")

    CommercialUseRestrictions: str = Field(alias="commercial_use_restrictions")

    OverallEvaluation: str   = Field(alias="overall_evaluation")
    OverallScore:      Score = Field(alias="overall_score")

    model_config = {"populate_by_name": True}



class DataTrustResponse(BaseModel):
    success:  bool
    report:   DatasetTrustEvaluateResponse | None = None
    error:    str | None                          = None
    trace_id: str | None                          = None
