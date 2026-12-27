# 💳 Credit Card Fraud Detection | End-to-End ML & MLOps System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white" alt="Python 3.13" />
  <img src="https://img.shields.io/badge/Random%20Forest-Deployed%20Model-228B22" alt="Random Forest" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?logo=mlflow&logoColor=white" alt="MLflow" />
  <img src="https://img.shields.io/badge/Render-Live-46E3B7?logo=render&logoColor=white" alt="Render" />
</p>

<p align="center"><strong>Detect suspicious transactions while balancing fraud recall, false alerts, and review capacity.</strong></p>

---

## 🚀 Live Demo

**[Launch the Credit Card Fraud Detection App](https://fraud-detection-ui-yya6.onrender.com/)**

- **Frontend:** [Streamlit on Render](https://fraud-detection-ui-yya6.onrender.com/)
- **Backend health:** [FastAPI `/health`](https://fraud-detection-j5nt.onrender.com/health)
- **API documentation:** [Swagger UI](https://fraud-detection-j5nt.onrender.com/docs)

**Production model:** Tuned Random Forest (`RF_Shallow`), API version `2.0.0`  
**Active decision threshold:** `0.487383` (validation F1-optimized)  
**Deployment:** Two Docker images running as Render services; Streamlit calls the FastAPI backend.

> **At a glance:** `RF_Shallow` is the **only deployed prediction model**. H2O AutoML XGBoost is an **offline benchmark**, not a second model in the web app. The deployed decision threshold was chosen on validation data; the test set was used only for final evaluation.

---

## 📌 Table of Contents

1. [Overview](#1-overview)
2. [Business Problem](#2-business-problem)
3. [Data & Exploratory Analysis](#3-data--exploratory-analysis)
4. [Methodology](#4-methodology)
5. [Model Comparison](#5-model-comparison)
6. [Tuning & Threshold Selection](#6-tuning--threshold-selection)
7. [Test Evaluation](#7-test-evaluation)
8. [Feature Importance & Error Analysis](#8-feature-importance--error-analysis)
9. [Application Architecture](#9-application-architecture)
10. [Experiment Tracking](#10-experiment-tracking)
11. [Run Locally](#11-run-locally)
12. [Docker & Render Deployment](#12-docker--render-deployment)
13. [API Reference](#13-api-reference)
14. [Limitations & Future Work](#14-limitations--future-work)
15. [Author](#15-author)

---

## 1. Overview

This project covers data validation, exploratory analysis, imbalanced classification, model comparison, threshold selection, API serving, a web application, Docker containerization, and cloud deployment.

For a transaction, the application provides a fraud probability, the applied threshold, a binary classification, and a readable label (`Fraud` or `Legitimate`).

### Technology Stack

| Category | Technology |
|---|---|
| Language | Python |
| Data processing & visualization | Pandas, NumPy, Matplotlib, Seaborn |
| Models compared | Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, H2O AutoML |
| Experiment tracking | MLflow |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Model artifact | Joblib |
| Containers | Docker, Docker Compose |
| Image registry | Docker Hub |
| Cloud hosting | Render |

---

## 2. Business Problem

Fraud makes up about 0.17% of transactions, so a model can reach very high accuracy while missing fraud. The key trade-offs are:

- **Recall:** How much fraud is caught?
- **Precision:** How many flagged transactions are really fraud?
- **Operational burden:** How many legitimate transactions are flagged?

The deployed model uses a validation F1-optimized threshold. A recall-oriented threshold was also evaluated, but was not deployed.

---

## 3. Data & Exploratory Analysis

**Source:** [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

| Property | Original | After removing exact duplicates |
|---|---:|---:|
| Transactions | 284,807 | 283,726 |
| Fraud cases | 492 | 473 |
| Legitimate cases | 284,315 | 283,253 |

- The inputs are `Time`, `V1`–`V28` (anonymized PCA components), and `Amount`.
- There are no missing values and no identical feature rows with conflicting labels.
- 1,081 duplicate rows were removed, 19 of them fraud.
- The data spans about 48 hours.
- `Amount` is highly right-skewed and overlaps heavily between classes.
- `V17`, `V14`, `V12`, and `V10` have the strongest negative correlations with fraud; `V11` and `V4` the strongest positive.

---

## 4. Methodology

```mermaid
flowchart TD
    A[Raw data] --> B[Remove exact duplicates]
    B --> C[Chronological split]
    C --> D[Fit preprocessing on training data]
    D --> E[Compare models on validation data]
    E --> F[Tune Random Forest]
    F --> G[Select thresholds on validation data]
    G --> H[Save model artifact]
    H --> I[FastAPI and Streamlit]
```

### Chronological Split

| Split | Rows | Fraud cases | `Time` range (seconds) |
|---|---:|---:|---|
| Train | 198,607 | 366 | 0 – 132,905 |
| Validation | 42,558 | 55 | 132,906 – 151,319 |
| Test | 42,561 | 52 | 151,320 – 172,792 |

The split is roughly 70/15/15 by time, with no feature-row overlap between splits.

### Preprocessing

1. Apply `log1p` to `Amount` (training skewness falls from 14.65 to 0.14).
2. Apply `StandardScaler` to `Time` and `Amount`, fitted on training data only.
3. Leave `V1`–`V28` unchanged.

---

## 5. Model Comparison

### Validation model comparison

Each model was evaluated at its own validation F1-optimized threshold.

| Model | Precision | Recall | F1 | Average precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest (baseline) | 1.0000 | 0.7818 | **0.8776** | **0.8634** | 0.9678 |
| XGBoost | 1.0000 | 0.7818 | **0.8776** | 0.8393 | 0.9879 |
| LightGBM | 0.9773 | 0.7818 | 0.8687 | 0.8386 | 0.9868 |
| CatBoost | 0.9545 | 0.7636 | 0.8485 | 0.8453 | **0.9884** |
| H2O AutoML (XGBoost leader) | 0.9333 | 0.7636 | 0.8400 | 0.8437 | 0.9822 |
| Logistic Regression (balanced) | 0.8542 | 0.7455 | 0.7961 | 0.8187 | 0.9820 |
| Logistic Regression (unweighted) | 0.6866 | 0.8364 | 0.7541 | 0.7545 | 0.9824 |

Random Forest was chosen for tuning: it tied for the best validation F1-score and had the highest average precision in this comparison. H2O AutoML used `max_models=3` with deep learning excluded.

### H2O AutoML leader (validation)

The H2O leaderboard selected an XGBoost model. The reported validation threshold was `0.3910534381866455`, giving precision **0.9333**, recall **0.7636**, F1 **0.8400**, average precision **0.8437**, and ROC-AUC **0.9822**. The validation confusion matrix was `[[42500, 3], [13, 42]]`.

> The validation figures above are not the H2O test results. Threshold selection was performed on validation data.

---

## 6. Tuning & Threshold Selection

### Random Forest Configurations

All use `class_weight="balanced_subsample"` and `random_state=42`.

| Configuration | Trees | Max depth | Min samples per leaf | Validation average precision |
|---|---:|---:|---:|---:|
| **RF_Shallow** | 100 | 10 | 2 | **0.8674** |
| RF_Regularized | 150 | 12 | 4 | 0.8661 |
| RF_Baseline | 200 | 15 | 2 | 0.8634 |

### RF_Shallow Operating Points (Validation)

| Metric | F1-optimized (deployed) | Recall-oriented alternative |
|---|---:|---:|
| Threshold | 0.487383 | 0.324274 |
| Precision | 1.0000 | 0.8070 |
| Recall | 0.8000 | 0.8364 |
| F1-score | 0.8889 | 0.8214 |
| Fraud caught | 44 of 55 | 46 of 55 |
| False positives | 0 | 11 |
| False negatives | 11 | 9 |

The alternative threshold maximizes recall with a false-positive rate of at most 0.05%. This limit is illustrative, not a measured business requirement. Validation ROC-AUC for `RF_Shallow` is 0.9743.

---

## 7. Test Evaluation

The chronological test set contains **42,561 transactions**, including **52 fraud cases**. Both models use their own thresholds selected on **validation**, and neither threshold was retuned on the test set. **Precision, recall and F1** depend on the threshold; **average precision and ROC-AUC** measure ranking across thresholds.

### RF_Shallow test performance

The following are the project’s reported Random Forest test results at two **validation-selected** thresholds. Only the F1-optimized threshold is used by the live application.

| Metric | F1-optimized (deployed) | Recall-oriented alternative |
|---|---:|---:|
| Threshold | 0.487383 | 0.324274 |
| Precision | **0.9286** | 0.7358 |
| Recall | **0.7500** | 0.7500 |
| F1-score | **0.8298** | 0.7429 |
| True positives | 39 | 39 |
| False positives | 3 | 14 |
| False negatives | 13 | 13 |
| True negatives | 42,506 | 42,495 |
| False-positive rate | 0.007% | 0.033% |

Random Forest **average precision = 0.7717** and **ROC-AUC = 0.9741**, independent of the threshold. The lower threshold caught no additional fraud on the test set and raised 11 more false alerts.

### Test-set comparison: Deployed Random Forest vs H2O AutoML XGBoost

| Test metric | **RF_Shallow (deployed)** | H2O AutoML XGBoost | Higher value |
|---|---:|---:|---|
| Precision | 0.9286 | **0.9444** | H2O |
| Recall | **0.7500** | 0.6538 | RF_Shallow |
| F1-score | **0.8298** | 0.7727 | RF_Shallow |
| Average precision | **0.7717** | 0.7184 | RF_Shallow |
| ROC-AUC | 0.9741 | **0.9818** | H2O |
| True positives | **39** | 34 | RF_Shallow |
| False positives | 3 | **2** | H2O (fewer) |
| False negatives | **13** | 18 | RF_Shallow (fewer) |
| True negatives | 42,506 | **42,507** | H2O |
| Decision threshold | 0.487383 | 0.391053 | Model-specific |

**H2O test confusion matrix:** `[[42507, 2], [18, 34]]`  
**H2O test model ID:** `XGBoost_1_AutoML_1_20261227_65742`  
**H2O fixed threshold:** `0.3910534381866455` (selected on validation). The validation leaderboard shown earlier had a different run-specific model ID; H2O IDs can change across runs, so do not treat those IDs as identical artifacts.

**Interpretation:** At their respective validation-selected thresholds, RF_Shallow detected **5 more fraud cases** (39 vs 34), with **1 additional false positive** (3 vs 2). RF_Shallow had higher reported test recall, F1, and average precision. H2O XGBoost had higher precision and ROC-AUC. These differences are descriptive, not a statistical significance claim.

> **Test-input consistency check:** The notebook comparison returned **42,561 rows and 52 fraud cases for each model**, with matching feature names, feature order, row indices, feature values, and labels. However, `X_test_h2o` was created as a copy of `X_test`, and both label arrays came from `y_test`; these checks establish consistency of the **current notebook variables**, not independent provenance of the earlier Random Forest evaluation. The Random Forest metrics above are the reported saved results; for a fully reproducible paired benchmark, rerun both saved models on the same frozen test rows and confirm the original row IDs. The table should be read as a comparison of **reported test results**, not proof of statistical superiority.

### Model selection conclusion

**RF_Shallow remains the deployed model.** On the reported test results, it catches **39 of 52** fraud cases compared with **34 of 52** for H2O, at the cost of **3** rather than **2** false positives. This favors RF_Shallow when detecting more fraud is the priority. H2O offers higher precision and ROC-AUC, so it may be preferable under a different alert-cost policy. Neither model is universally better; the results are based on a small number of fraud cases.

---

## 8. Feature Importance & Error Analysis

### Feature Importance (`RF_Shallow`)

| Method | Top features |
|---|---|
| Impurity-based (training) | V14 (0.187), V10 (0.117), V17 (0.101), V4 (0.098), V12 (0.097) |
| Permutation (validation, average precision) | V4 (0.067), V12 (0.046), V14 (0.022), V10 (0.020), V11 (0.016) |

The top five impurity-based features account for about 60% of total importance. Because the features are PCA-transformed, their business meaning is unknown.

### Validation Errors

- Missed fraud occurs across different amounts. Several cases have very low scores, while others sit close to the threshold.
- At the 0.324274 threshold, 10 of the 11 false positives have an amount of 1.00 or less. This has not been compared with the amounts of all legitimate transactions, so it does not establish that small amounts increase false-positive risk.

---

## 9. Application Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI on Render]
    UI -->|HTTPS /predict| API[FastAPI on Render]
    API --> PRE[Validation and preprocessing]
    PRE --> RF[RF_Shallow model]
    RF --> TH[Decision threshold]
    TH --> API
    API -->|Prediction JSON| UI
```

| Component | Responsibility |
|---|---|
| `streamlit_app.py` | Transaction input, API status, prediction display |
| `app.py` | FastAPI endpoints and request handling |
| `fraud_prediction.py` | Input validation, preprocessing, inference |
| `models/fraud_detection_model.joblib` | Model, scaler, feature order, and both thresholds |
| `Dockerfile` / `Dockerfile.ui` | Backend and frontend containers |
| `docker-compose.yml` | Local API and UI orchestration |

The notebook's prediction function rejects missing features, missing or non-numeric values, infinite values, and negative `Time` or `Amount`. It supports an `f1` strategy (default) and a `business` strategy. The deployed Streamlit UI presents predictions from the updated Random Forest only.

---

## 10. Experiment Tracking

MLflow with a SQLite backend (`sqlite:///mlflow.db`) records the final runs under the experiment `Credit_Card_Fraud_Detection`:

- `RF_Shallow_F1_Optimized`: parameters, validation metrics, model, deployment artifact, and prediction code
- `RF_Shallow_Business_Threshold`: validation metrics for the alternative threshold

H2O AutoML results and its model artifact were also logged. **H2O is evaluated as a comparison model, not served in the deployed Streamlit app.**

---

## 11. Run Locally

```bash
git clone https://github.com/KashishPundir/CreditCard-Fraud-Detection.git
cd CreditCard-Fraud-Detection
pip install -r requirements.txt
```

Start FastAPI:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

In a second terminal, start Streamlit. **Windows Command Prompt:**

```cmd
set API_BASE_URL=http://localhost:8000
streamlit run streamlit_app.py
```

**macOS/Linux:**

```bash
export API_BASE_URL=http://localhost:8000
streamlit run streamlit_app.py
```

Open `http://localhost:8501`. API docs are at `http://localhost:8000/docs`.

---

## 12. Docker & Render Deployment

| Component | Docker Hub image | Render service |
|---|---|---|
| API | `kashish1303/fraud-detection-api:rf-v2` | `fraud-detection` |
| UI | `kashish1303/fraud-detection-ui:rf-v2` | `fraud-detection-ui` |

Build and run locally:

```bash
docker compose up --build -d
docker compose ps
docker compose down # stop services
```

On Render, the frontend's `API_BASE_URL` must be the backend base URL:

```text
API_BASE_URL=https://fraud-detection-j5nt.onrender.com
```

Image publication and Render updates are manual release steps. Both `rf-v2` services were deployed successfully and the live prediction flow was tested.

---

## 13. API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | API and model status |
| `/predict` | POST | Transaction fraud inference |
| `/docs` | GET | Interactive Swagger documentation |

**Input:** `Time`, `V1`–`V28`, `Amount`  
**Response fields:** `fraud_probability`, `threshold`, `prediction`, `prediction_label`

See the [live `/docs` page](https://fraud-detection-j5nt.onrender.com/docs) for the exact schema.

---

## 14. Limitations & Future Work

### Limitations

- Random Forest test recall is lower than validation recall (0.75 vs 0.80); average precision is also lower (0.7717 vs 0.8674).
- H2O XGBoost test recall is lower than its validation recall (0.6538 vs 0.7636); average precision falls from 0.8437 to 0.7184.
- Models and thresholds were selected on the same validation set, so validation scores (including 100% precision) may be optimistic.
- Only 55 validation and 52 test fraud cases make metrics noisy; differences are not statistically established.
- Current notebook feature/label arrays match, but the previously recorded Random Forest results should be reproduced using its saved production artifact and frozen test-row IDs for a definitive paired comparison.
- The data covers about two days, so long-term drift cannot be assessed.
- This is a demonstration system without authentication, load testing, monitoring, or automatic retraining.

### Future Improvements

- Validate thresholds across several time windows and rerun both saved models on frozen, explicitly identified test rows.
- Quantify the cost of false positives and false negatives for business-driven model selection.
- Add automated API, UI, and integration tests.
- Add drift monitoring, prediction logging, and retraining criteria.
- Add authentication and rate limiting.
- Automate image releases and deployment checks.

---

## 15. Author

**Kashish Pundir**  
GitHub: [KashishPundir](https://github.com/KashishPundir)

---

<p align="center"><em>Fraud detection is about trade-offs, not accuracy alone.</em></p>
<p align="center">⭐ If you found this project useful, consider starring the repository.</p>
