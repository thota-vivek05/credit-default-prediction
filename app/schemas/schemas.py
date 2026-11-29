from typing import Dict, List, Optional

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator
)


class ApplicantInput(BaseModel):

    """Input schema for a single loan applicant."""
    model_config = ConfigDict(
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "age": 45,
                "monthly_income": 6500,
                "debt_ratio": 0.35,
                "revolving_utilization": 0.28,
                "open_credit_lines": 4,
                "real_estate_loans": 1,
                "dependents": 2,
                "times_late_30_59": 0,
                "times_late_60_89": 0,
                "times_late_90": 0
            }
        }
    )
    age: int = Field(..., ge=18, le=100)
    monthly_income: Optional[float] = Field(
        ...,
        ge=0
    )
    debt_ratio: float = Field(
        ...,
        ge=0,
        le=10
    )
    revolving_utilization: float = Field(
        ...,
        ge=0,
        le=1
    )
    open_credit_lines: int = Field(..., ge=0)
    real_estate_loans: int = Field(..., ge=0)
    dependents: Optional[int] = Field(
        ...,
        ge=0
    )
    times_late_30_59: int = Field(..., ge=0)
    times_late_60_89: int = Field(..., ge=0)
    times_late_90: int = Field(..., ge=0)

    @field_validator(
        "revolving_utilization",
        mode="before"
    )
    @classmethod
    def cap_utilization(cls, v):
        value = float(v)
        if value == float("inf"):
            raise ValueError(
                "Utilization must be finite"
            )
        return min(value, 1.0)


class ShapSummary(BaseModel):
    
    top_positive_factors: List[str]
    top_negative_factors: List[str]


class ModelMetadata(BaseModel):

    model_id: Optional[str] = None
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    is_calibrated: Optional[bool] = None


class PredictionResponse(ModelMetadata):

    """Response schema for a single prediction."""
    prediction_id: str
    default_probability: float
    risk_level: str
    decision: str
    confidence: float
    shap_summary: ShapSummary
    low_risk_threshold: Optional[float] = None
    medium_risk_threshold: Optional[float] = None


class BatchPredictionResponse(BaseModel):
    
    """Response schema for batch predictions."""
    total: int
    predictions: List[PredictionResponse]
    approved: int
    rejected: int
    review: int


class ExplainResponse(ModelMetadata):

    """Historical SHAP explanation."""
    prediction_id: str
    default_probability: float
    risk_level: str
    shap_values: Dict[str, float]
    feature_values: Dict[str, Optional[float]]
    base_value: float
    shap_output_space: Optional[str] = None


class HealthResponse(ModelMetadata):

    status: str
    total_predictions: int
    uptime_seconds: float
    trained_at: Optional[str] = None
