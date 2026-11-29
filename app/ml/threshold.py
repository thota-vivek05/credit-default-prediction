
"""
Threshold Optimization.

Optimizes classification thresholds using
independent validation data.

Usage:
    python -m app.ml.threshold
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix
)

from app.ml.train import (
    load_data,
    preprocess,
    split_data
)


MODEL_PATHS = {
    "XGBoost": "models/xgboost_model.pkl",
    "LightGBM": "models/lightgbm_model.pkl"
}

OUTPUT_DIR = Path("reports")

# Illustrative business cost assumptions
FALSE_NEGATIVE_COST = 5
FALSE_POSITIVE_COST = 1

TARGET_RECALL = 0.75


def evaluate_thresholds(y_true, probabilities):

    results = []

    thresholds = np.linspace(
        0.01,
        0.99,
        99
    )

    for threshold in thresholds:

        y_pred = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).ravel()

        cost = (
            fn * FALSE_NEGATIVE_COST
            + fp * FALSE_POSITIVE_COST
        )

        results.append({
            "threshold": round(
                float(threshold), 4
            ),

            "precision": precision_score(
                y_true,
                y_pred,
                zero_division=0
            ),

            "recall": recall_score(
                y_true,
                y_pred,
                zero_division=0
            ),

            "f1": f1_score(
                y_true,
                y_pred,
                zero_division=0
            ),

            "f2": fbeta_score(
                y_true,
                y_pred,
                beta=2,
                zero_division=0
            ),

            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),

            "business_cost": int(cost)
        })

    return pd.DataFrame(results)


def select_thresholds(results):

    best_f1 = results.loc[
        results["f1"].idxmax()
    ]

    best_f2 = results.loc[
        results["f2"].idxmax()
    ]

    best_cost = results.loc[
        results["business_cost"].idxmin()
    ]

    eligible = results[
        results["recall"] >= TARGET_RECALL
    ]

    best_recall = None

    if not eligible.empty:

        best_recall = eligible.sort_values(
            ["precision", "threshold"],
            ascending=False
        ).iloc[0].to_dict()

    return {
        "best_f1": best_f1.to_dict(),

        "best_f2": best_f2.to_dict(),

        "minimum_cost": best_cost.to_dict(),

        "target_recall": best_recall
    }


def plot_threshold_metrics(results, model_name):

    plt.figure(figsize=(9, 6))

    for metric in [
        "precision",
        "recall",
        "f1",
        "f2"
    ]:

        plt.plot(
            results["threshold"],
            results[metric],
            label=metric.upper(),
            linewidth=2
        )

    best_f1_threshold = results.loc[
        results["f1"].idxmax(),
        "threshold"
    ]

    plt.axvline(
        best_f1_threshold,
        linestyle="--",
        color="gray",
        label=(
            f"Best F1 threshold = "
            f"{best_f1_threshold:.2f}"
        )
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Metric Score")
    plt.title(
        f"{model_name} Threshold Optimization"
    )

    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "figures" /
        f"{model_name.lower()}_threshold_metrics.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def optimize():

    (OUTPUT_DIR / "figures").mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()

    X, y = preprocess(df)

    (
        _, _, X_val, _,
        _, _, y_val, _
    ) = split_data(X, y)

    all_results = {}

    for name, path in MODEL_PATHS.items():

        artifact = joblib.load(path)
        
        if not isinstance(artifact, dict):
            raise ValueError(
                f"{path} contains a legacy model artifact "
                f"of type {type(artifact).__name__}. "
                "Retrain using the updated training pipeline."
            )

        required_keys = [
            "model",
            "calibrated_model",
            "model_id"
        ]

        missing_keys = [
            key for key in required_keys
            if key not in artifact
        ]

        if missing_keys:
            raise ValueError(
                f"{path} is missing artifact keys: "
                f"{missing_keys}"
            )

        model = artifact["calibrated_model"]

        probabilities = model.predict_proba(
            X_val
        )[:, 1]

        results = evaluate_thresholds(
            y_val,
            probabilities
        )

        selected = select_thresholds(
            results
        )

        all_results[name] = {
            "model_id": artifact["model_id"],
            "strategies": selected
        }

        results.to_csv(
            OUTPUT_DIR /
            f"{name.lower()}_threshold_analysis.csv",
            index=False
        )

        plot_threshold_metrics(
            results,
            name
        )

        print(f"\n{name} Threshold Results")
        print("=" * 50)

        for strategy, metrics in selected.items():

            print(f"\nStrategy: {strategy}")

            if metrics is None:

                print("Target recall not achieved.")
                continue

            for key, value in metrics.items():

                print(f"{key}: {value}")

    with open(
        "models/threshold_metrics.json",
        "w"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4
        )

    print("\nThreshold optimization completed.")


if __name__ == "__main__":

    optimize()
