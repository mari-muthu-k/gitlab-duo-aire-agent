from __future__ import annotations
from typing import Annotated
from pydantic import BaseModel, Field, field_validator



Score = Annotated[float, Field(ge=0.0, le=1.0)]

class GovernanceRequest(BaseModel):
    """Validated input payload for /agents/aigovernor/evaluate"""
    model_name:      str       = Field(..., min_length=1, max_length=200)
    datasource_file: list[str] = Field(..., min_length=1)
    documentation:   str       = Field(..., min_length=1)
    intended_use:    str       = Field(..., min_length=1)
    dependency_data: list[str] = Field(..., min_length=1)

    @field_validator("datasource_file", "dependency_data")
    @classmethod
    def _no_empty_urls(cls, urls: list[str]) -> list[str]:
        cleaned = [u.strip() for u in urls if u.strip()]
        if not cleaned:
            raise ValueError("URL list must contain at least one non-empty entry.")
        return cleaned

    model_config = {
        "json_schema_extra": {
            "example": {
                "model_name": "iris-classifier-v2",
                "datasource_file": ["https://www.kaggle.com/datasets/uciml/iris"],
                "documentation": "LR classifier. Accuracy 97%. Limitations: Iris only.",
                "intended_use": "Educational demo — low risk.",
                "dependency_data": ["https://pypi.org/project/torch/"],
            }
        }
    }



class DatasetComplianceResponse(BaseModel):
    Classification:        str   = Field(alias="classification")
    ComplianceNotes:       str   = Field(alias="compliance_notes")
    ComplianceScore:       Score = Field(alias="compliance_score")
    LicenseResults:        str   = Field(alias="license_results")
    LicenseScore:          Score = Field(alias="license_score")
    ContainsPII:           bool  = Field(alias="contains_pii")
    ContainsSensitiveData: bool  = Field(alias="contains_sensitive_data")
    CommerciallyRestricted:bool  = Field(alias="commercially_restricted")
    OverallEvaluation:     str   = Field(alias="overall_evaluation")
    OverallScore:          Score = Field(alias="overall_score")

    model_config = {"populate_by_name": True}


class AiGovernorResponse(BaseModel):
    ModelName:                    str | None                  = Field(alias="model_name")
    ModelType:                    str | None                  = Field(alias="model_type")
    InferenceType:                str | None                  = Field(alias="inference_type")
    DatasetCompliance:            DatasetComplianceResponse   = Field(alias="dataset_compliance")
    IntendedUseCompliance:        str                         = Field(alias="intended_use_compliance")
    HumanReviewRequired:          bool                        = Field(alias="human_review_required")
    DocumentationScore:           Score                       = Field(alias="documentation_score")
    DocumentationSuggestion:      str                         = Field(alias="documentation_suggestion")
    DependencyComplianceScore:    Score                       = Field(alias="dependency_compliance_score")
    DependencyComplianceSuggestion: str                       = Field(alias="dependency_compliance_suggestion")
    OverallComplianceScore:       Score                       = Field(alias="overall_compliance_score")
    OverallAnalysis:              str                         = Field(alias="overall_analysis")
    OverallScore:                 Score                       = Field(alias="overall_score")

    model_config = {"populate_by_name": True}



class GovernanceResponse(BaseModel):
    success:  bool
    report:   AiGovernorResponse | None = None
    error:    str | None                = None
    trace_id: str | None                = None
