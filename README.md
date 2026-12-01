# Credit Default Prediction System

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-ML-green)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerization-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-30%20passed-brightgreen)

An end-to-end machine learning system for estimating the probability of credit default, generating explainable risk assessments, and serving predictions through a REST API with persistent model-level audit records.

The project compares **XGBoost and LightGBM** on 150,000 credit-risk records and integrates Bayesian hyperparameter optimization, probability calibration, cost-sensitive threshold selection, SHAP explanations, FastAPI, and PostgreSQL.

> Developed as an educational ML engineering project, not a validated lending decision system.

## Project highlights

| Metric | Result |
|---|---:|
| Dataset size | 150,000 records |
| Engineered input features | 14 |
| Hyperparameter optimization | 100 Optuna trials per model |
| Cross-validation | 5-fold stratified |
| LightGBM test ROC-AUC | 0.8691 |
| LightGBM default-class recall | 61.40% |
| LightGBM calibrated Brier score | 0.04887 |
| Automated tests | 30 passed |

## Table of contents

- [Problem statement](#problem-statement)
- [System architecture](#system-architecture)
- [Dataset and feature engineering](#dataset-and-feature-engineering)
- [Model development](#model-development)
- [Model performance](#model-performance)
- [Threshold optimization](#threshold-optimization)
- [Explainability and model tracking](#explainability-and-model-tracking)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [API reference](#api-reference)
- [Docker deployment](#docker-deployment)
- [Testing](#testing)
- [Limitations and future work](#limitations-and-future-work)

## Problem statement

Credit default prediction is an imbalanced binary classification problem in which the objective is to estimate the probability that a borrower experiences serious delinquency within two years. Missing a potential defaulter and incorrectly flagging a reliable borrower have different business consequences.

This project explores how to build a reproducible ML workflow that balances discrimination, probability calibration, decision thresholds, explainability, and prediction traceability.

## System architecture

```mermaid
flowchart TD
    A[Credit risk dataset] --> B[Preprocessing and feature engineering]
    B --> C[Stratified data split]
    C --> D[Training set]
    D --> E[Optuna and 5-fold CV]
    E --> F[XGBoost and LightGBM]
    C --> G[Calibration set]
    F --> H[Sigmoid calibration]
    G --> H
    H --> I[Versioned model artifacts]
    C --> J[Validation set]
    H --> K[Threshold optimization]
    J --> K
    C --> L[Test set]
    H --> M[Model evaluation and reports]
    L --> M
    N[API client] --> O[FastAPI and Pydantic]
    O --> P[Shared feature pipeline]
    P --> Q[Model inference]
    I --> Q
    Q --> R[Risk assessment]
    P --> S[SHAP TreeExplainer]
    I --> S
    R --> T[(PostgreSQL)]
    S --> T
    T --> U[Historical explanation API]
```

## Dataset and feature engineering

The project uses the [Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) training dataset (`cs-training.csv`), with the target `SeriousDlqin2yrs`.

| Class | Records | Share |
|---|---:|---:|
| No default | 139,974 | 93.32% |
| Default | 10,026 | 6.68% |
| Total | 150,000 | 100% |

### Data partitioning

| Partition | Records | Share | Purpose |
|---|---:|---:|---|
| Training | 90,000 | 60% | Model fitting and cross-validation |
| Calibration | 15,000 | 10% | Probability calibration |
| Validation | 15,000 | 10% | Threshold selection |
| Test | 30,000 | 20% | Performance evaluation |

Stratified splitting with random seed 42 preserves the minority-class proportion across partitions.

### Feature engineering

Ten original borrower attributes describe age, income, debt ratio, credit utilization, open credit lines, real estate loans, dependents, and historical late payments. Four additional features are constructed:

| Feature | Description |
|---|---|
| `income_per_dependent` | Monthly income divided by dependents plus one |
| `total_late_payments` | Sum of the three late-payment frequency features |
| `log_income` | Log-transformed monthly income using `log1p` |
| `utilization_x_debt` | Interaction between credit utilization and debt ratio |

The shared feature pipeline performs numeric conversion, missing-value handling, and feature construction for training and inference. Missing income and dependent values can be handled by the tree-based models.

## Model development

- **XGBoost and LightGBM:** gradient-boosted decision tree classifiers.
- **Optuna:** 100 hyperparameter trials per classifier, using the TPE sampler and mean stratified cross-validation ROC-AUC as the objective.
- **Class weighting:** tuned `scale_pos_weight` to address the approximately 14:1 class imbalance.
- **Probability calibration:** sigmoid calibration on a separate calibration partition using frozen fitted classifiers.
- **Threshold optimization:** validation-based comparison of F1, F2, minimum estimated cost, and target recall.
- **Model persistence:** Joblib artifacts containing the raw classifier, calibrated classifier, model ID, version, feature names, and hyperparameters.

## Model performance

The following results are from the 30,000-record test partition using calibrated probabilities and a common binary classification threshold of 0.15.

| Metric | XGBoost | LightGBM |
|---|---:|---:|
| Mean CV ROC-AUC | 0.864808 | **0.864824** |
| Test ROC-AUC | 0.868637 | **0.869112** |
| Average precision | 0.407334 | **0.407550** |
| Default precision | **36.98%** | 33.59% |
| Default recall | 55.76% | **61.40%** |
| Default F1-score | **0.444710** | 0.434215 |
| Brier score ↓ | 0.048932 | **0.048870** |
| Log loss ↓ | 0.178725 | **0.176814** |
| Final classifier fit time | 1.6877 s | **0.9444 s** |
| Hyperparameter tuning time | **674.70 s** | 3364.81 s |
| Recorded test inference time | **0.0294 s** | 0.0573 s |

LightGBM is the selected model based on mean CV ROC-AUC. The difference is marginal, however: XGBoost has better precision and F1 at the common threshold and lower measured tuning and inference times. These timings are specific to the experimental environment and are not general performance guarantees.

### ROC and precision-recall curves

![ROC curves](reports/figures/roc_curves.png)

![Precision-recall curves](reports/figures/precision_recall_curves.png)

Average precision and recall are particularly relevant because the default class represents only 6.68% of the dataset.

### Confusion matrices

| XGBoost | LightGBM |
|---|---|
| ![XGBoost confusion matrix](reports/figures/xgboost_confusion_matrix.png) | ![LightGBM confusion matrix](reports/figures/lightgbm_confusion_matrix.png) |

The thresholds used in these figures should be read from their labels; the performance table above uses 0.15 for both models.

### Probability calibration

| Model | Uncalibrated Brier score | Calibrated Brier score | Reduction |
|---|---:|---:|---:|
| XGBoost | 0.067791 | 0.048932 | 27.82% |
| LightGBM | 0.104084 | 0.048870 | 53.05% |

| XGBoost | LightGBM |
|---|---|
| ![XGBoost calibration curve](reports/figures/xgboost_calibration_curve.png) | ![LightGBM calibration curve](reports/figures/lightgbm_calibration_curve.png) |

Calibration substantially reduced the Brier score of both classifiers in this experiment.

## Threshold optimization

The decision threshold is optimized on the separate 15,000-record validation partition. An illustrative business cost function assigns five cost units to a false negative and one to a false positive:

```text
Estimated cost = 5 × False Negatives + False Positives
```

| Model | Strategy | Threshold | Precision | Recall | Estimated cost |
|---|---|---:|---:|---:|---:|
| XGBoost | Best F1 | 0.16 | 35.76% | 50.45% | 3394 |
| XGBoost | Best F2 | 0.05 | 22.11% | 74.68% | 3908 |
| XGBoost | Minimum cost | 0.13 | 33.48% | 54.24% | 3376 |
| XGBoost | Target recall | 0.04 | 19.65% | 79.76% | 4287 |
| LightGBM | Best F1 | 0.25 | 38.34% | 46.56% | 3431 |
| LightGBM | Best F2 | 0.07 | 23.10% | 72.08% | 3807 |
| LightGBM | Minimum cost | 0.15 | 31.77% | 56.83% | 3389 |
| LightGBM | Target recall | 0.05 | 20.12% | 78.36% | 4205 |

![LightGBM threshold analysis](reports/figures/lightgbm_threshold_metrics.png)

![XGBoost threshold analysis](reports/figures/xgboost_threshold_metrics.png)

LightGBM's minimum-cost threshold of **0.15** is retained for binary evaluation. The assumed cost ratio is illustrative, not derived from actual financial losses.

### API risk policy

The API uses a separate three-level demonstration policy:

| Calibrated default probability | Risk level | Decision |
|---|---|---|
| Below 0.10 | LOW | APPROVE |
| 0.10 to below 0.25 | MEDIUM | REVIEW |
| 0.25 or higher | HIGH | REJECT |

These risk boundaries are configurable and have not been independently optimized. They are distinct from the binary evaluation threshold.

## Explainability and model tracking

SHAP TreeExplainer identifies features that increase or decrease the underlying classifier's default score. Explanations are computed in **raw log-odds space**, not calibrated probability space.

PostgreSQL stores prediction IDs, default probabilities, risk levels, decisions, input data, SHAP values, feature values, SHAP base values, model IDs, model names, model versions, calibration status, and risk thresholds.

Historical explanations are retrieved from stored records rather than recomputed using the currently active model. Legacy records with incomplete explanation metadata are preserved and return an unavailable-explanation response instead of fabricated explanations.

## Technology stack

| Layer | Technologies |
|---|---|
| Language and data processing | Python, pandas, NumPy |
| Machine learning | XGBoost, LightGBM, scikit-learn |
| Optimization | Optuna |
| Explainability | SHAP |
| Visualization | Matplotlib, Seaborn |
| Model serialization | Joblib |
| REST API | FastAPI, Uvicorn, Pydantic |
| Database | PostgreSQL, SQLAlchemy |
| Containerization | Docker, Docker Compose |
| Testing | pytest, HTTPX |

## Project structure

```text
credit-default-prediction/
├── app/
│   ├── api/
│   │   ├── predict.py
│   │   ├── batch.py
│   │   └── explain.py
│   ├── db/
│   │   ├── database.py
│   │   ├── models.py
│   │   └── migrate.py
│   ├── ml/
│   │   ├── pipeline.py
│   │   ├── train.py
│   │   ├── model.py
│   │   ├── explainer.py
│   │   ├── threshold.py
│   │   └── evaluate.py
│   ├── schemas/
│   │   └── schemas.py
│   ├── config.py
│   └── main.py
├── data/
│   └── cs-training.csv
├── models/
│   ├── xgboost_model.pkl
│   ├── lightgbm_model.pkl
│   ├── model_metrics.json
│   └── threshold_metrics.json
├── reports/
│   ├── figures/
│   └── model_comparison.csv
├── tests/
│   └── test_api.py
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

Data, models, and reports are local or generated artifacts; their presence in a fresh clone depends on what is distributed with the repository.

## Getting started

### 1. Clone and install

```bash
git clone https://github.com/thota-vivek05/credit-default-prediction.git
cd credit-default-prediction
python -m venv .venv
```

Activate the virtual environment on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

### 2. Prepare the dataset and train models

Download `cs-training.csv` from the [competition dataset page](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) and place it in `data/` in accordance with the dataset terms.

If compatible trained artifacts are not already available, generate them with:

```bash
python -m app.ml.train
python -m app.ml.threshold
python -m app.ml.evaluate
```

Training performs 100 optimization trials per model and can take considerable time. Load Joblib artifacts only from trusted sources.

### 3. Configure the environment

Copy `.env.example` to `.env` and configure the following values (local development example):

```dotenv
DATABASE_URL=postgresql://cs_user:cs_pass@localhost:5432/credit_scoring
MODEL_FILE=lightgbm_model.pkl
MODEL_PATH=./models/lightgbm_model.pkl
DEFAULT_THRESHOLD=0.15
LOW_RISK_THRESHOLD=0.10
MEDIUM_RISK_THRESHOLD=0.25
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=False
```

`MODEL_PATH` selects the locally served model; `MODEL_FILE` selects the Docker-mounted artifact. Use development credentials only for local testing and never commit real secrets.

### 4. Start PostgreSQL and initialize the schema

```bash
docker compose up -d db
python -m app.db.migrate
```

### 5. Start the API

```bash
python -m uvicorn app.main:app --reload
```

- API: http://localhost:8000
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- Health check: http://localhost:8000/health

## API reference

| Method | Endpoint | Description |
|---|---|---|
| POST | `/predict` | Score an individual applicant |
| POST | `/batch` | Score multiple applicants |
| GET | `/explain/{prediction_id}` | Retrieve a stored SHAP explanation |
| GET | `/health` | Check API and active model status |

### Example prediction request

Send the following JSON to `POST /predict` through Swagger UI:

```json
{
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
```

The response includes the prediction ID, calibrated default probability, risk level, decision, confidence proxy, model metadata, and a summary of the top positive and negative SHAP factors. The confidence proxy is a distance-from-0.5 score, not a validated uncertainty estimate.

### Model switching

To switch to XGBoost, set `MODEL_PATH=./models/xgboost_model.pkl` in `.env` and restart the local API. For Docker, set `MODEL_FILE=xgboost_model.pkl` and recreate the API container. The health endpoint reports the active model ID and version.

## Docker deployment

Docker Compose defines API and PostgreSQL services. Ensure that the selected model artifact exists in the local `models/` directory and that database initialization or migration has been completed as described above.

Stop any local Uvicorn process using port 8000 before starting the containerized API.

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f api
```

To stop the services while retaining the database volume:

```bash
docker compose down
```

The updated application has been verified locally with Docker-hosted PostgreSQL; final rebuilt API-container verification remains a follow-up task.

## Testing

```bash
python -m pytest tests/ -v
```

Latest recorded local result:

```text
30 passed, 1 warning in 1.25s
```

Tests cover request schema validation, feature engineering, risk classification, missing-value handling, single/batch feature consistency, model metadata, historical explanations, missing prediction IDs, and legacy explanation handling.

Manual API smoke tests returned HTTP 200 for prediction, batch prediction, explanation retrieval, health, and interactive documentation. Database queries also verified persisted LightGBM model metadata and SHAP explanation fields.

## Limitations and future work

- Validate the model on external and out-of-time credit-risk datasets.
- Assess fairness, subgroup performance, and the appropriateness of borrower features.
- Replace hypothetical error costs with validated lending economics and optimize the three-level risk policy.
- Audit feature handling at API boundaries for full training-serving consistency.
- Complete live model-switching and rebuilt Docker integration tests.
- Add CI/CD, model monitoring, data drift detection, and periodic calibration checks.
- Introduce authentication, access control, secure secret management, and appropriate data-retention policies before any real deployment.

The dataset has a limited historical scope, and the reported metrics do not establish real-world lending suitability. The test partition has already been inspected; a fresh external holdout would strengthen future evaluation.

## Author

**Thota Vivek** — [GitHub](https://github.com/thota-vivek05)

Developed as a hands-on project in machine learning, credit risk analytics, explainable AI, API development, and ML engineering.

## Acknowledgements

- Kaggle's Give Me Some Credit competition and dataset contributors.
- The open-source XGBoost, LightGBM, scikit-learn, Optuna, SHAP, FastAPI, and PostgreSQL communities.
- Existing credit-scoring implementations consulted during development.
