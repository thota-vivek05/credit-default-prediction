
from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    Integer,
    Float,
    String,
    DateTime,
    JSON,
    Boolean
)

from app.db.database import Base


class Prediction(Base):

    __tablename__ = "predictions"

    id = Column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    prediction_id = Column(
        String(64),
        unique=True,
        nullable=False,
        index=True
    )

    default_probability = Column(Float, nullable=False)

    risk_level = Column(String(16), nullable=False)

    decision = Column(String(16), nullable=False)

    confidence = Column(Float)

    input_data = Column(JSON)

    # Model tracking
    model_id = Column(String(64), nullable=True)

    model_name = Column(String(32), nullable=True)

    model_version = Column(String(16), nullable=True)

    is_calibrated = Column(Boolean, nullable=True)

    # Decision thresholds
    low_risk_threshold = Column(Float, nullable=True)

    medium_risk_threshold = Column(Float, nullable=True)

    # Historical SHAP explanations
    shap_values = Column(JSON)

    shap_base_value = Column(Float, nullable=True)

    feature_values = Column(JSON, nullable=True)

    shap_output_space = Column(String(32), nullable=True)

    created_at = Column(
        DateTime,
        default=lambda: datetime.now(
            timezone.utc
        ).replace(tzinfo=None)
    )
