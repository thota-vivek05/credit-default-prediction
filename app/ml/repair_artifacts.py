
"""
Recover calibrated model artifacts without retraining.

Usage:
    python -m app.ml.repair_artifacts
"""

import json
import joblib
import numpy as np

from pathlib import Path
from datetime import datetime, timezone

from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score,
    log_loss
)

from app.ml.train import (
    load_data,
    preprocess,
    split_data
)


MODEL_PATHS = {
    "XGBoost": Path("models/xgboost_model.pkl"),
    "LightGBM": Path("models/lightgbm_model.pkl")
}

METRICS_PATH = Path("models/model_metrics.json")


def repair():

    print("Recovering model artifacts")
    print("=" * 50)

    # Reproduce the original dataset split
    df = load_data()

    X, y = preprocess(df)

    (
        X_train,
        X_cal,
        X_val,
        X_test,
        y_train,
        y_cal,
        y_val,
        y_test
    ) = split_data(X, y)

    print(f"Training: {len(X_train):,}")
    print(f"Calibration: {len(X_cal):,}")
    print(f"Validation: {len(X_val):,}")
    print(f"Testing: {len(X_test):,}")

    # Load previously saved metrics
    with open(METRICS_PATH, "r") as file:

        results = json.load(file)

    metrics_by_name = {
        item["model"]: item
        for item in results["models"]
    }

    repaired_artifacts = {}

    for model_name, model_path in MODEL_PATHS.items():

        print(f"\nRecovering {model_name}...")

        loaded = joblib.load(model_path)

        # Skip already repaired models
        if isinstance(loaded, dict):

            if "calibrated_model" in loaded:

                print("Already repaired. Skipping.")
                continue

            raise ValueError(
                f"Unexpected artifact format: {model_path}"
            )

        raw_model = loaded

        # Recalibrate without refitting the raw model
        calibrated_model = CalibratedClassifierCV(
            estimator=FrozenEstimator(raw_model),
            method="sigmoid"
        )

        calibrated_model.fit(X_cal, y_cal)

        # Verify against original training metrics
        probabilities = calibrated_model.predict_proba(
            X_test
        )[:, 1]

        recovered_metrics = {
            "roc_auc": roc_auc_score(
                y_test, probabilities
            ),
            "brier_score": brier_score_loss(
                y_test, probabilities
            ),
            "log_loss": log_loss(
                y_test, probabilities
            )
        }

        original_metrics = metrics_by_name[model_name]

        for metric, recovered in recovered_metrics.items():

            original = original_metrics[metric]

            print(
                f"{metric}: "
                f"original={original:.6f}, "
                f"recovered={recovered:.6f}"
            )

            if not np.isclose(
                original,
                recovered,
                atol=1e-6,
                rtol=0
            ):

                raise ValueError(
                    f"{model_name}: {metric} mismatch. "
                    "Check dataset, split and preprocessing."
                )

        print("Original metrics successfully reproduced.")

        artifact = {
            "model": raw_model,

            "calibrated_model": calibrated_model,

            "model_name": model_name,

            "model_version": "2.0.0",

            "model_id": original_metrics["model_id"],

            "is_calibrated": True,

            # Original training timestamp is unknown
            "trained_at": None,

            "recovered_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "feature_names": list(X_train.columns),

            "best_params": raw_model.get_params()
        }

        repaired_artifacts[model_path] = artifact

    # Save only after all recovery checks pass
    for model_path, artifact in repaired_artifacts.items():

        temporary_path = model_path.with_suffix(".tmp")

        joblib.dump(
            artifact,
            temporary_path
        )

        temporary_path.replace(model_path)

        print(f"\nSaved repaired artifact: {model_path}")

    print("\nArtifact recovery completed successfully.")


if __name__ == "__main__":

    repair()
