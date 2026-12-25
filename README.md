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
 
**Production model:** Tuned Random Forest (`RF_Shallow`), version `2.0.0`  
**Active decision threshold:** approximately `0.487383` (validation F1-optimized)  
**Deployment:** Two Docker images running as Render services; the Streamlit UI calls the FastAPI backend.
 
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
 
---
 
## 3. Data & Exploratory Analysis
 
**Source:** [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/saurabhbadole/credit-card-dataset)
 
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
 
Validation results, each model at its own F1-optimized threshold:
 
| Model | Precision | Recall | F1 | Average precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest (baseline) | 1.0000 | 0.7818 | 0.8776 | **0.8634** | 0.9678 |
| XGBoost | 1.0000 | 0.7818 | 0.8776 | 0.8393 | 0.9879 |
| LightGBM | 0.9773 | 0.7818 | 0.8687 | 0.8386 | 0.9868 |
| CatBoost | 0.9545 | 0.7636 | 0.8485 | 0.8453 | **0.9884** |
| H2O AutoML (XGBoost leader) | 0.9333 | 0.7636 | 0.8400 | 0.8437 | 0.9822 |
| Logistic Regression (balanced) | 0.8542 | 0.7455 | 0.7961 | 0.8187 | 0.9820 |
| Logistic Regression (unweighted) | 0.6866 | 0.8364 | 0.7541 | 0.7545 | 0.9824 |
 
Random Forest was chosen for tuning: it tied for the best F1-score and had the highest average precision. H2O AutoML was run with `max_models=3` and deep learning excluded.
 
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
 
`RF_Shallow` was evaluated on the chronological test set (42,561 transactions, 52 fraud cases) with both thresholds fixed from validation.
 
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
 
Average precision is **0.7717** and ROC-AUC is **0.9741** (both independent of the threshold).
 
The lower threshold caught no additional fraud on the test set and raised 11 more false alerts. Recall fell from 0.80 on validation to 0.75 on test at the deployed threshold.
 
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
- At the 0.324274 threshold, 10 of the 11 false positives have an amount of 1.00 or less. This has not been compared with the amounts of all legitimate transactions, so it does not show that small amounts raise false-positive risk.
 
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
 
The notebook's prediction function rejects missing features, missing or non-numeric values, infinite values, and negative `Time` or `Amount`. It supports an `f1` strategy (default) and a `business` strategy.
 
---
 
## 10. Experiment Tracking
 
MLflow with a SQLite backend (`sqlite:///mlflow.db`) records the final runs under the experiment `Credit_Card_Fraud_Detection`:
 
- `RF_Shallow_F1_Optimized`: parameters, validation metrics, model, deployment artifact, and prediction code
- `RF_Shallow_Business_Threshold`: validation metrics for the alternative threshold
 
H2O AutoML results and its model artifact were also logged.
 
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
docker compose down   # stop services
```
 
On Render, the frontend's `API_BASE_URL` must be the backend base URL:
 
```text
API_BASE_URL=https://fraud-detection-j5nt.onrender.com
```
 
Image publication and Render updates are manual release steps.
 
---
 
## 13. API Reference
 
| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | API and model status |
| `/predict` | POST | Transaction fraud inference |
| `/docs` | GET | Interactive Swagger documentation |
 
**Input:** `Time`, `V1`–`V28`, `Amount`
 
**Response fields:** `fraud_probability`, `threshold`, `prediction`, `prediction_label`
 
See the live `/docs` page for the exact schema.
 
---
 
## 14. Limitations & Future Work
 
### Limitations
 
- Test performance is below validation performance (recall 0.75 vs. 0.80, average precision 0.77 vs. 0.87).
- Models and thresholds were selected on the same validation set, so validation scores (including 100% precision) are likely optimistic.
- Only 55 validation and 52 test fraud cases make metrics noisy.
- The data covers about two days, so long-term drift cannot be assessed.
- This is a demonstration system without authentication, load testing, monitoring, or automatic retraining.
 
### Future Improvements
 
- Validate thresholds across several time windows.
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
 
