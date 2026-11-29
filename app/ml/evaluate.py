
"""
Model Evaluation and Visualization.

Generates:
    1. ROC curves
    2. Precision-recall curves
    3. Confusion matrices
    4. Calibration curves
    5. Model comparison CSV

Usage:
    python -m app.ml.evaluate
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    brier_score_loss
)

from sklearn.calibration import calibration_curve

from app.ml.train import (
    load_data,
    preprocess,
    RANDOM_STATE,
    DEFAULT_THRESHOLD
)


OUTPUT_DIR = Path("reports/figures")

MODEL_PATHS = {
    "XGBoost": "models/xgboost_model.pkl",
    "LightGBM": "models/lightgbm_model.pkl"
}

COLORS = {
    "XGBoost": "#2563eb",
    "LightGBM": "#16a34a"
}


def load_models():

    models = {}

    for name, path in MODEL_PATHS.items():

        artifact = joblib.load(path)

        models[name] = {
            "raw": artifact["model"],
            "calibrated": artifact["calibrated_model"]
        }

    return models


def load_test_data():

    df = load_data()

    X, y = preprocess(df)

    # Reproduce the exact original test split
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X_test, y_test


def save_figure(filename):

    plt.tight_layout()

    path = OUTPUT_DIR / filename

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {path}")


# ==========================================
# ROC CURVES
# ==========================================

def plot_roc_curves(y_test, probabilities):

    plt.figure(figsize=(8, 6))

    for name, proba in probabilities.items():

        fpr, tpr, _ = roc_curve(
            y_test, proba
        )

        auc = roc_auc_score(
            y_test, proba
        )

        plt.plot(
            fpr,
            tpr,
            color=COLORS[name],
            linewidth=2,
            label=f"{name} (AUC = {auc:.4f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.2)

    save_figure("roc_curves.png")


# ==========================================
# PRECISION-RECALL CURVES
# ==========================================

def plot_pr_curves(y_test, probabilities):

    plt.figure(figsize=(8, 6))

    for name, proba in probabilities.items():

        precision, recall, _ = (
            precision_recall_curve(
                y_test, proba
            )
        )

        ap = average_precision_score(
            y_test, proba
        )

        plt.plot(
            recall,
            precision,
            color=COLORS[name],
            linewidth=2,
            label=f"{name} (AP = {ap:.4f})"
        )

    prevalence = np.mean(y_test)

    plt.axhline(
        prevalence,
        linestyle="--",
        color="gray",
        label=f"Baseline = {prevalence:.4f}"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve Comparison")
    plt.legend()
    plt.grid(alpha=0.2)

    save_figure("precision_recall_curves.png")


# ==========================================
# CONFUSION MATRICES
# ==========================================

def plot_confusion_matrices(
    y_test,
    probabilities,
    thresholds
):

    for name, proba in probabilities.items():

        threshold = thresholds[name]

        y_pred = (
            proba >= threshold
        ).astype(int)

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        )

        fig, ax = plt.subplots(
            figsize=(7, 6)
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=[
                "No Default",
                "Default"
            ]
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            values_format="d"
        )

        ax.set_title(
            f"{name} Confusion Matrix\n"
            f"Threshold = {threshold:.3f}"
        )

        save_figure(
            f"{name.lower()}_confusion_matrix.png"
        )


# ==========================================
# CALIBRATION CURVES
# ==========================================

def plot_calibration_curves(
    models,
    X_test,
    y_test
):

    for name, model in models.items():

        plt.figure(figsize=(8, 6))

        for model_type in ["raw", "calibrated"]:

            proba = model[model_type].predict_proba(
                X_test
            )[:, 1]

            observed, predicted = calibration_curve(
                y_test,
                proba,
                n_bins=10,
                strategy="quantile"
            )

            brier = brier_score_loss(
                y_test, proba
            )

            plt.plot(
                predicted,
                observed,
                marker="o",
                linewidth=2,
                label=(
                    f"{model_type.capitalize()} "
                    f"(Brier = {brier:.4f})"
                )
            )

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray",
            label="Perfect calibration"
        )

        plt.xlabel("Mean Predicted Probability")
        plt.ylabel("Observed Default Frequency")
        plt.title(f"{name} Calibration Curve")
        plt.legend()
        plt.grid(alpha=0.2)

        save_figure(
            f"{name.lower()}_calibration_curve.png"
        )


# ==========================================
# MAIN EVALUATION
# ==========================================

def evaluate():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    models = load_models()

    X_test, y_test = load_test_data()

    probabilities = {
        name: model["calibrated"].predict_proba(
            X_test
        )[:, 1]

        for name, model in models.items()
    }

    thresholds = {
        name: DEFAULT_THRESHOLD
        for name in models
    }

    plot_roc_curves(
        y_test,
        probabilities
    )

    plot_pr_curves(
        y_test,
        probabilities
    )

    plot_confusion_matrices(
        y_test,
        probabilities,
        thresholds
    )

    plot_calibration_curves(
        models,
        X_test,
        y_test
    )

    with open("models/model_metrics.json") as file:

        results = json.load(file)

    comparison = pd.DataFrame(
        results["models"]
    )

    comparison.to_csv(
        "reports/model_comparison.csv",
        index=False
    )

    print("\nModel Comparison")
    print("=" * 50)

    print(comparison.to_string(index=False))

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":

    evaluate()
