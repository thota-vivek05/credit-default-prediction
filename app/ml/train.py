"""
Model Training Script
Downloads data, engineers features, trains XGBoost with Optuna,
saves model artifact.

Usage:
    python app/ml/train.py
"""
import joblib
import optuna
import numpy as np
import pandas as pd
from pathlib import Path


from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
import time
import json
from datetime import datetime, timezone
from uuid import uuid4


from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from sklearn.metrics import (
    brier_score_loss,
    log_loss
)

from xgboost import XGBClassifier

from app.ml.pipeline import transform_features

optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_PATH = "./data/cs-training.csv"

XGBOOST_MODEL_PATH = "./models/xgboost_model.pkl"
LIGHTGBM_MODEL_PATH = "./models/lightgbm_model.pkl"
METRICS_PATH = "./models/model_metrics.json"

N_TRIALS = 100
RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.15


def load_data() -> pd.DataFrame:
    if not Path(DATA_PATH).exists():
        print("⚠️  Dataset not found.")
        print("📥 Download from: https://www.kaggle.com/c/GiveMeSomeCredit/data")
        print(f"   Place cs-training.csv in: {DATA_PATH}")
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, index_col=0)
    print(f"✅ Loaded {len(df):,} records")
    return df



def preprocess(df: pd.DataFrame):

    df = df.dropna(
        subset=["SeriousDlqin2yrs"]
    ).copy()

    df = df.rename(columns={
        "RevolvingUtilizationOfUnsecuredLines":
            "revolving_utilization",

        "age":
            "age",

        "NumberOfTime30-59DaysPastDueNotWorse":
            "times_late_30_59",

        "DebtRatio":
            "debt_ratio",

        "MonthlyIncome":
            "monthly_income",

        "NumberOfOpenCreditLinesAndLoans":
            "open_credit_lines",

        "NumberOfTimes90DaysLate":
            "times_late_90",

        "NumberRealEstateLoansOrLines":
            "real_estate_loans",

        "NumberOfTime60-89DaysPastDueNotWorse":
            "times_late_60_89",

        "NumberOfDependents":
            "dependents",
    })

    X = transform_features(df)

    y = df["SeriousDlqin2yrs"].astype(int).to_numpy()

    return X, y


def objective_xgboost(trial, X_train, y_train):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0, 5),
        "reg_alpha": trial.suggest_float("reg_alpha", 0, 2),
        "reg_lambda": trial.suggest_float("reg_lambda", 0, 2),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1, 15),
        "eval_metric": "auc",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    model = XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
    return scores.mean()

def objective_lightgbm(trial, X_train, y_train):

    max_depth = trial.suggest_int("max_depth", 3, 10)

    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators", 200, 800
        ),

        "max_depth": max_depth,

        "num_leaves": trial.suggest_int(
            "num_leaves", 8, min(2 ** max_depth, 128)
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.3, log=True
        ),

        "min_child_samples": trial.suggest_int(
            "min_child_samples", 20, 150
        ),

        "subsample": trial.suggest_float(
            "subsample", 0.6, 1.0
        ),

        "subsample_freq": 1,

        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.6, 1.0
        ),

        "reg_alpha": trial.suggest_float(
            "reg_alpha", 0, 2
        ),

        "reg_lambda": trial.suggest_float(
            "reg_lambda", 0, 2
        ),

        "scale_pos_weight": trial.suggest_float(
            "scale_pos_weight", 1, 15
        ),

        "objective": "binary",
        "random_state": RANDOM_STATE,
        "verbosity": -1,
        "n_jobs": -1
    }

    model = LGBMClassifier(**params)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1
    )

    return scores.mean()

def calibrate_model(model, X_cal, y_cal):
    """
    Calibrate probabilities using unseen calibration data.

    The original classifier remains unchanged.
    """

    calibrated_model = CalibratedClassifierCV(
        estimator=FrozenEstimator(model),
        method="sigmoid"
    )

    calibrated_model.fit(X_cal, y_cal)

    return calibrated_model

def evaluate_model(
    model,
    X_test,
    y_test,
    model_name,
    training_time,
    best_cv_auc,
    tuning_time
):

    start = time.perf_counter()

    y_pred_proba = model.predict_proba(X_test)[:, 1]

    inference_time = time.perf_counter() - start

    y_pred = (
        y_pred_proba >= DEFAULT_THRESHOLD
    ).astype(int)

    metrics = {
        "model": model_name,

        "cv_roc_auc": float(best_cv_auc),

        "roc_auc": float(
            roc_auc_score(y_test, y_pred_proba)
        ),

        "average_precision": float(
            average_precision_score(y_test, y_pred_proba)
        ),

        "precision": float(
            precision_score(
                y_test, y_pred, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test, y_pred, zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_test, y_pred, zero_division=0
            )
        ),
        
        "brier_score": float(
            brier_score_loss(y_test, y_pred_proba)
        ),

        "log_loss": float(
            log_loss(y_test, y_pred_proba)
        ),

        "threshold": DEFAULT_THRESHOLD,

        "training_time_seconds": round(training_time, 4),

        "tuning_time_seconds": round(tuning_time, 4),

        "inference_time_seconds": round(inference_time, 4)
    }

    print(f"\n{'=' * 50}")
    print(f"{model_name} Results")
    print(f"{'=' * 50}")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["No Default", "Default"],
            zero_division=0
        )
    )

    return metrics

def save_model_artifact(
    model,
    calibrated_model,
    model_name,
    model_path,
    best_params
):

    artifact = {
        "model": model,

        "calibrated_model": calibrated_model,

        "model_name": model_name,

        "model_version": "2.0.0",

        "model_id": (
            f"{model_name.lower()}-{uuid4().hex[:12]}"
        ),

        "trained_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "feature_names": list(model.feature_names_in_),

        "best_params": best_params
    }

    joblib.dump(artifact, model_path)

    print(f"Model saved to {model_path}")

    return artifact["model_id"]

def split_data(X, y):

    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_dev
    )

    X_cal, X_val, y_cal, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    return (
        X_train, X_cal, X_val, X_test,
        y_train, y_cal, y_val, y_test
    )

def train():

    print("Credit Scoring Model Training")
    print("=" * 50)

    # 1. Load and preprocess data
    df = load_data()
    X, y = preprocess(df)

    print(
        f"Class distribution: "
        f"{np.bincount(y.astype(int))}"
    )

    # 2. Train-test split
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

    Path("./models").mkdir(exist_ok=True)

    all_metrics = []

    # ==========================================
    # XGBOOST
    # ==========================================

    print("\nOptimizing XGBoost...")

    xgb_study = optuna.create_study(
        study_name="xgboost_credit_v2",
        storage="sqlite:///models/optuna_studies.db",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE
        )
    )

    start = time.perf_counter()

    remaining_trials = max(
        0,
        N_TRIALS - len(xgb_study.trials)
    )

    xgb_study.optimize(
        lambda trial: objective_xgboost(
            trial, X_train, y_train
        ),
        n_trials=remaining_trials,
        show_progress_bar=True
    )

    xgb_tuning_time = time.perf_counter() - start

    xgb_params = xgb_study.best_params.copy()

    xgb_params.update({
        "eval_metric": "auc",
        "random_state": RANDOM_STATE,
        "n_jobs": -1
    })

    print("Best XGBoost parameters:")
    print(xgb_params)

    xgb_model = XGBClassifier(**xgb_params)

    start = time.perf_counter()

    xgb_model.fit(X_train, y_train)

    xgb_training_time = time.perf_counter() - start

    start = time.perf_counter()

    xgb_calibrated = calibrate_model(
        xgb_model,
        X_cal,
        y_cal
    )

    xgb_calibration_time = time.perf_counter() - start

    xgb_metrics = evaluate_model(
        xgb_calibrated,
        X_test,
        y_test,
        "XGBoost",
        xgb_training_time,
        xgb_study.best_value,
        xgb_tuning_time
    )

    xgb_metrics["calibration_time_seconds"] = round(
        xgb_calibration_time, 4
    )

    xgb_metrics["uncalibrated_brier_score"] = float(
        brier_score_loss(
            y_test,
            xgb_model.predict_proba(X_test)[:, 1]
        )
    )

    xgb_metrics["model_id"] = save_model_artifact(
        xgb_model,
        xgb_calibrated,
        "XGBoost",
        XGBOOST_MODEL_PATH,
        xgb_params
    )

    all_metrics.append(xgb_metrics)


    print(f"XGBoost saved to {XGBOOST_MODEL_PATH}")

    # ==========================================
    # LIGHTGBM
    # ==========================================

    print("\nOptimizing LightGBM...")

    lgbm_study = optuna.create_study(
        study_name="lightgbm_credit_v2",
        storage="sqlite:///models/optuna_studies.db",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE
        )
    )

    start = time.perf_counter()

    remaining_trials = max(
        0,
        N_TRIALS - len(lgbm_study.trials)
    )

    lgbm_study.optimize(
        lambda trial: objective_lightgbm(
            trial, X_train, y_train
        ),
        n_trials=remaining_trials,
        show_progress_bar=True
    )

    lgbm_tuning_time = time.perf_counter() - start

    lgbm_params = lgbm_study.best_params.copy()

    lgbm_params.update({
        "objective": "binary",
        "subsample_freq": 1,
        "random_state": RANDOM_STATE,
        "verbosity": -1,
        "n_jobs": -1
    })

    print("Best LightGBM parameters:")
    print(lgbm_params)

    lgbm_model = LGBMClassifier(**lgbm_params)

    start = time.perf_counter()

    lgbm_model.fit(X_train, y_train)

    lgbm_training_time = time.perf_counter() - start
    
    start = time.perf_counter()

    lgbm_calibrated = calibrate_model(
        lgbm_model,
        X_cal,
        y_cal
    )

    lgbm_calibration_time = time.perf_counter() - start

    lgbm_metrics = evaluate_model(
        lgbm_calibrated,
        X_test,
        y_test,
        "LightGBM",
        lgbm_training_time,
        lgbm_study.best_value,
        lgbm_tuning_time
    )

    lgbm_metrics["calibration_time_seconds"] = round(
        lgbm_calibration_time, 4
    )

    lgbm_metrics["uncalibrated_brier_score"] = float(
        brier_score_loss(
            y_test,
            lgbm_model.predict_proba(X_test)[:, 1]
        )
    )

    lgbm_metrics["model_id"] = save_model_artifact(
        lgbm_model,
        lgbm_calibrated,
        "LightGBM",
        LIGHTGBM_MODEL_PATH,
        lgbm_params
    )

    all_metrics.append(lgbm_metrics)


    print(f"LightGBM saved to {LIGHTGBM_MODEL_PATH}")

    # ==========================================
    # MODEL COMPARISON
    # ==========================================

    comparison = pd.DataFrame(all_metrics)

    print("\nModel Comparison")
    print("=" * 50)

    print(comparison.to_string(index=False))

    best_model = max(
        all_metrics,
        key=lambda metrics: metrics["cv_roc_auc"]
    )

    print(
        f"\nRecommended model based on CV ROC-AUC: "
        f"{best_model['model']}"
    )

    # Save evaluation results
    results = {
        "recommended_model": best_model["model"],

        "selection_metric": "cv_roc_auc",

        "models": all_metrics,

        "best_parameters": {
            "XGBoost": xgb_params,
            "LightGBM": lgbm_params
        }
    }

    with open(METRICS_PATH, "w") as file:
        json.dump(results, file, indent=4)

    print(f"Metrics saved to {METRICS_PATH}")

if __name__ == "__main__":
    train()
