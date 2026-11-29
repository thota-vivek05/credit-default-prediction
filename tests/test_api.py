"""
API endpoint tests.
Run: pytest tests/ -v
"""
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

SAMPLE_APPLICANT = {
    "age": 45,
    "monthly_income": 6500.0,
    "debt_ratio": 0.35,
    "revolving_utilization": 0.28,
    "open_credit_lines": 4,
    "real_estate_loans": 1,
    "dependents": 2,
    "times_late_30_59": 0,
    "times_late_60_89": 0,
    "times_late_90": 0,
}


class TestSchemas:
    def test_valid_applicant_input(self):
        from app.schemas.schemas import ApplicantInput
        applicant = ApplicantInput(**SAMPLE_APPLICANT)
        assert applicant.age == 45
        assert applicant.monthly_income == 6500.0

    def test_invalid_age_too_young(self):
        from app.schemas.schemas import ApplicantInput
        from pydantic import ValidationError
        data = {**SAMPLE_APPLICANT, "age": 10}
        with pytest.raises(ValidationError):
            ApplicantInput(**data)

    def test_utilization_capped_at_1(self):
        from app.schemas.schemas import ApplicantInput
        data = {**SAMPLE_APPLICANT, "revolving_utilization": 1.5}
        applicant = ApplicantInput(**data)
        assert applicant.revolving_utilization == 1.0

    def test_negative_income_invalid(self):
        from app.schemas.schemas import ApplicantInput
        from pydantic import ValidationError
        data = {**SAMPLE_APPLICANT, "monthly_income": -100}
        with pytest.raises(ValidationError):
            ApplicantInput(**data)


class TestFeaturePipeline:
    def test_engineer_features_returns_dataframe(self):
        import pandas as pd
        from app.ml.pipeline import engineer_features
        features = engineer_features(SAMPLE_APPLICANT)
        assert isinstance(features, pd.DataFrame)

    def test_engineer_features_correct_columns(self):
        from app.ml.pipeline import engineer_features, FEATURE_NAMES
        features = engineer_features(SAMPLE_APPLICANT)
        assert list(features.columns) == FEATURE_NAMES

    def test_engineer_features_income_per_dependent(self):
        from app.ml.pipeline import engineer_features
        features = engineer_features(SAMPLE_APPLICANT)
        expected = 6500 / (2 + 1)
        assert abs(features["income_per_dependent"].iloc[0] - expected) < 0.01

    def test_engineer_features_total_late_payments(self):
        from app.ml.pipeline import engineer_features
        data = {**SAMPLE_APPLICANT, "times_late_30_59": 2, "times_late_60_89": 1, "times_late_90": 0}
        features = engineer_features(data)
        assert features["total_late_payments"].iloc[0] == 3

    def test_engineer_features_batch(self):
        import pandas as pd
        from app.ml.pipeline import engineer_features_batch
        records = [SAMPLE_APPLICANT, SAMPLE_APPLICANT]
        features = engineer_features_batch(records)
        assert isinstance(features, pd.DataFrame)
        assert len(features) == 2


class TestModelHelpers:
    def test_get_risk_level_low(self):
        from app.ml.model import CreditScoringModel
        assert CreditScoringModel.get_risk_level(0.05, 0.10, 0.25) == "LOW"

    def test_get_risk_level_medium(self):
        from app.ml.model import CreditScoringModel
        assert CreditScoringModel.get_risk_level(0.15, 0.10, 0.25) == "MEDIUM"

    def test_get_risk_level_high(self):
        from app.ml.model import CreditScoringModel
        assert CreditScoringModel.get_risk_level(0.50, 0.10, 0.25) == "HIGH"

    def test_get_decision_approve(self):
        from app.ml.model import CreditScoringModel
        assert CreditScoringModel.get_decision("LOW") == "APPROVE"

    def test_get_decision_review(self):
        from app.ml.model import CreditScoringModel
        assert CreditScoringModel.get_decision("MEDIUM") == "REVIEW"

    def test_get_decision_reject(self):
        from app.ml.model import CreditScoringModel
        assert CreditScoringModel.get_decision("HIGH") == "REJECT"

    def test_get_confidence_high_probability(self):
        from app.ml.model import CreditScoringModel
        confidence = CreditScoringModel.get_confidence(0.9)
        assert confidence == 0.8

    def test_get_confidence_low_probability(self):
        from app.ml.model import CreditScoringModel
        confidence = CreditScoringModel.get_confidence(0.05)
        assert confidence == 0.9

    def test_get_confidence_boundary(self):
        from app.ml.model import CreditScoringModel
        confidence = CreditScoringModel.get_confidence(0.5)
        assert confidence == 0.0


class TestUpdatedSchemas:

    def test_missing_income_allowed(self):

        from app.schemas.schemas import ApplicantInput

        data = {
            **SAMPLE_APPLICANT,
            "monthly_income": None
        }

        applicant = ApplicantInput(**data)

        assert applicant.monthly_income is None

    def test_missing_dependents_allowed(self):

        from app.schemas.schemas import ApplicantInput

        data = {
            **SAMPLE_APPLICANT,
            "dependents": None
        }

        applicant = ApplicantInput(**data)

        assert applicant.dependents is None

    def test_negative_utilization_invalid(self):

        from app.schemas.schemas import ApplicantInput
        from pydantic import ValidationError

        data = {
            **SAMPLE_APPLICANT,
            "revolving_utilization": -0.5
        }

        with pytest.raises(ValidationError):

            ApplicantInput(**data)

    def test_missing_shap_feature_allowed(self):

        from app.schemas.schemas import ExplainResponse

        response = ExplainResponse(
            prediction_id="test-001",
            default_probability=0.12,
            risk_level="MEDIUM",
            shap_values={
                "Monthly Income": 0.15
            },
            feature_values={
                "Monthly Income": None
            },
            base_value=-2.5
        )

        assert response.feature_values[
            "Monthly Income"
        ] is None


class TestPipelineConsistency:

    def test_single_and_batch_consistency(self):

        import pandas as pd

        from app.ml.pipeline import (
            engineer_features,
            engineer_features_batch
        )

        single = engineer_features(
            SAMPLE_APPLICANT
        )

        batch = engineer_features_batch(
            [SAMPLE_APPLICANT]
        )

        pd.testing.assert_frame_equal(
            single,
            batch
        )

    def test_missing_income_preserved(self):

        import pandas as pd

        from app.ml.pipeline import engineer_features

        data = {
            **SAMPLE_APPLICANT,
            "monthly_income": None
        }

        features = engineer_features(data)

        assert pd.isna(
            features["monthly_income"].iloc[0]
        )

        assert pd.isna(
            features["log_income"].iloc[0]
        )

    def test_missing_dependents_preserved(self):

        import pandas as pd

        from app.ml.pipeline import engineer_features

        data = {
            **SAMPLE_APPLICANT,
            "dependents": None
        }

        features = engineer_features(data)

        assert pd.isna(
            features["income_per_dependent"].iloc[0]
        )


class TestModelTracking:

    def test_prediction_has_model_columns(self):

        from app.db.models import Prediction

        columns = Prediction.__table__.columns.keys()

        required = [
            "model_id",
            "model_name",
            "model_version",
            "is_calibrated",
            "low_risk_threshold",
            "medium_risk_threshold",
            "shap_base_value",
            "feature_values",
            "shap_output_space"
        ]

        for column in required:

            assert column in columns

    def test_prediction_response_metadata(self):

        from app.schemas.schemas import (
            PredictionResponse,
            ShapSummary
        )

        response = PredictionResponse(
            prediction_id="test-001",
            default_probability=0.05,
            risk_level="LOW",
            decision="APPROVE",
            confidence=0.9,
            model_id="lightgbm-test",
            model_name="LightGBM",
            model_version="2.0.0",
            is_calibrated=True,
            shap_summary=ShapSummary(
                top_positive_factors=[],
                top_negative_factors=[]
            )
        )

        assert response.model_name == "LightGBM"

        assert response.is_calibrated is True

        assert response.model_id == "lightgbm-test"


class TestHistoricalExplanation:

    @pytest.fixture
    def client_and_db(self):

        from fastapi import FastAPI

        from app.api.explain import router
        from app.db.database import get_db

        app = FastAPI()

        app.include_router(router)

        mock_db = MagicMock()

        app.dependency_overrides[get_db] = (
            lambda: mock_db
        )

        with TestClient(app) as client:

            yield client, mock_db

    def test_original_model_preserved(
        self,
        client_and_db
    ):

        client, db = client_and_db

        record = MagicMock()

        record.prediction_id = "test-001"

        record.default_probability = 0.12

        record.risk_level = "MEDIUM"

        record.model_id = "xgboost-original"

        record.model_name = "XGBoost"

        record.model_version = "2.0.0"

        record.is_calibrated = True

        record.shap_values = {
            "Age": -0.25
        }

        record.feature_values = {
            "Age": 45.0
        }

        record.shap_base_value = -2.5

        record.shap_output_space = "raw_log_odds"

        db.query.return_value.filter.return_value.first.return_value = record

        response = client.get(
            "/explain/test-001"
        )

        assert response.status_code == 200

        data = response.json()

        assert data["model_name"] == "XGBoost"

        assert data["model_id"] == "xgboost-original"

        assert data["shap_values"]["Age"] == -0.25

    def test_prediction_not_found(
        self,
        client_and_db
    ):

        client, db = client_and_db

        db.query.return_value.filter.return_value.first.return_value = None

        response = client.get(
            "/explain/nonexistent"
        )

        assert response.status_code == 404

    def test_legacy_explanation_unavailable(
        self,
        client_and_db
    ):

        client, db = client_and_db

        record = MagicMock()

        record.shap_values = {"Age": -0.25}

        record.shap_base_value = None

        record.feature_values = None

        db.query.return_value.filter.return_value.first.return_value = record

        response = client.get(
            "/explain/legacy-prediction"
        )

        assert response.status_code == 409
