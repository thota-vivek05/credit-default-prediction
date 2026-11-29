
"""
Model loader and inference engine.

Supports XGBoost, LightGBM, calibrated probabilities
and model artifact metadata.
"""

import joblib
import hashlib
import numpy as np
import pandas as pd

from pathlib import Path
from functools import lru_cache


class CreditScoringModel:

    MODEL_VERSION = "1.0.0"

    def __init__(self, model_path: str):

        self.model_path = Path(model_path)

        artifact = self._load_model()

        # New artifact format
        if isinstance(artifact, dict):

            self.model = artifact["model"]

            self.calibrated_model = artifact[
                "calibrated_model"
            ]

            self.model_name = artifact["model_name"]

            self.MODEL_VERSION = artifact["model_version"]

            self.model_id = artifact["model_id"]

            self.feature_names = artifact["feature_names"]

            self.trained_at = artifact.get("trained_at")

            self.is_calibrated = True

        # Backward compatibility with old models
        else:

            self.model = artifact

            self.calibrated_model = None

            self.model_name = type(self.model).__name__

            self.model_id = (
                "legacy-"
                + hashlib.sha256(
                    self.model_path.read_bytes()
                ).hexdigest()[:12]
            )

            self.feature_names = list(
                self.model.feature_names_in_
            )

            self.trained_at = None

            self.is_calibrated = False

    def _load_model(self):

        if not self.model_path.exists():

            raise FileNotFoundError(
                f"Model not found at {self.model_path}. "
                "Run `python -m app.ml.train` first."
            )

        return joblib.load(self.model_path)

    def predict_proba(
        self,
        features: pd.DataFrame
    ) -> np.ndarray:

        features = features[self.feature_names]

        if self.calibrated_model is not None:

            return self.calibrated_model.predict_proba(
                features
            )[:, 1]

        return self.model.predict_proba(features)[:, 1]

    def predict_single(
        self,
        features: pd.DataFrame
    ) -> float:

        return float(self.predict_proba(features)[0])

    @staticmethod
    def get_risk_level(
        probability: float,
        low_threshold: float,
        medium_threshold: float
    ) -> str:

        if probability < low_threshold:
            return "LOW"

        elif probability < medium_threshold:
            return "MEDIUM"

        return "HIGH"

    @staticmethod
    def get_decision(risk_level: str) -> str:

        return {
            "LOW": "APPROVE",
            "MEDIUM": "REVIEW",
            "HIGH": "REJECT",
        }[risk_level]

    @staticmethod
    def get_confidence(probability: float) -> float:
        """
        Binary prediction certainty proxy.

        Not a statistical confidence estimate or
        confidence in the business decision.
        """

        return round(abs(probability - 0.5) * 2, 4)


@lru_cache(maxsize=2)
def get_model(model_path: str) -> CreditScoringModel:

    return CreditScoringModel(model_path)
