
"""
Historical SHAP explanation endpoint.

Returns the explanation generated when
the original prediction was made.
"""

from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import Prediction
from app.schemas.schemas import ExplainResponse


router = APIRouter()


@router.get(
    "/explain/{prediction_id}",
    response_model=ExplainResponse
)
def explain_prediction(
    prediction_id: str,
    db: Session = Depends(get_db)
):

    record = (
        db.query(Prediction)
        .filter(
            Prediction.prediction_id == prediction_id
        )
        .first()
    )

    if record is None:

        raise HTTPException(
            status_code=404,
            detail="Prediction not found"
        )

    # Legacy records may not have a complete explanation
    if (
        record.shap_values is None
        or record.shap_base_value is None
        or record.feature_values is None
    ):

        raise HTTPException(
            status_code=409,
            detail=(
                "Complete historical explanation "
                "is unavailable for this prediction."
            )
        )

    return ExplainResponse(
        prediction_id=record.prediction_id,

        default_probability=record.default_probability,

        risk_level=record.risk_level,

        model_id=record.model_id,

        model_name=record.model_name,

        model_version=record.model_version,

        is_calibrated=record.is_calibrated,

        shap_values=record.shap_values,

        feature_values=record.feature_values,

        base_value=record.shap_base_value,

        shap_output_space=record.shap_output_space
    )
