
import pandas as pd
import numpy as np


def predict_fraud(input_df, artifacts, strategy="f1"):

    if not isinstance(input_df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if input_df.empty:
        raise ValueError("Input DataFrame cannot be empty.")

    model = artifacts["model"]
    scaler = artifacts["scaler"]
    feature_columns = artifacts["feature_columns"]
    scale_columns = artifacts["scale_columns"]

    if strategy == "f1":
        threshold = artifacts["f1_threshold"]
    elif strategy == "business":
        threshold = artifacts["business_threshold"]
    else:
        raise ValueError("Strategy must be 'f1' or 'business'.")

    missing = set(feature_columns) - set(input_df.columns)

    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = input_df[feature_columns].copy()

    for col in feature_columns:
        X[col] = pd.to_numeric(X[col], errors="raise")

    if X.isnull().any().any():
        raise ValueError("Input contains missing values.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Input contains infinite or invalid values.")

    if (X["Amount"] < 0).any():
        raise ValueError("Transaction Amount cannot be negative.")

    if (X["Time"] < 0).any():
        raise ValueError("Transaction Time cannot be negative.")

    X["Amount"] = np.log1p(X["Amount"])

    X[scale_columns] = scaler.transform(X[scale_columns])

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    return pd.DataFrame({
        "Fraud_Score": probabilities,
        "Prediction": predictions,
        "Risk_Label": np.where(
            predictions == 1,
            "Fraud",
            "Legitimate"
        )
    }, index=input_df.index)
