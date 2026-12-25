from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, field_validator

import pandas as pd
import numpy as np
import joblib

from fraud_prediction import predict_fraud


# --------------------------------------------------
# Load tuned Random Forest bundle
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "fraud_detection_model.joblib"

artifacts = joblib.load(MODEL_PATH)

model = artifacts["model"]
threshold = float(artifacts["f1_threshold"])
feature_names = artifacts["feature_columns"]


# --------------------------------------------------
# Create FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Fraud prediction API using Tuned Random Forest",
    version="2.0.0"
)


# --------------------------------------------------
# Request schema
# --------------------------------------------------

class Transaction(BaseModel):

    model_config = ConfigDict(extra="forbid")

    Time: float

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    Amount: float

    @field_validator("Time", "Amount")
    @classmethod
    def validate_nonnegative(cls, value):
        if not np.isfinite(value) or value < 0:
            raise ValueError("Time and Amount must be finite and nonnegative.")
        return value


# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": "RF_Shallow",
        "version": "2.0.0"
    }


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(transaction: Transaction):

    try:

        # Convert request to DataFrame
        input_data = transaction.model_dump()

        X = pd.DataFrame(
            [input_data],
            columns=feature_names
        )

        # Apply saved preprocessing and model
        result = predict_fraud(
            X,
            artifacts,
            strategy="f1"
        )

        fraud_probability = float(
            result["Fraud_Score"].iloc[0]
        )

        prediction = int(
            result["Prediction"].iloc[0]
        )

        label = result["Risk_Label"].iloc[0]

        # Preserve existing API response format
        return {
            "fraud_probability": fraud_probability,
            "threshold": threshold,
            "prediction": prediction,
            "prediction_label": label
        }

    except (ValueError, TypeError) as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Prediction failed."
        )