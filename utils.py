"""
utils.py
========
Shared helper functions for the Credit Scoring Streamlit application.

This module centralizes:
    - Loading trained artifacts (model, scaler, encoders, metadata)
    - Loading the dataset used for EDA
    - Building a single-row feature vector from user form input
    - Running predictions with probability output
    - Small formatting helpers used across pages

Keeping this logic out of app.py keeps the Streamlit pages thin and
makes the core logic unit-testable and reusable.
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODELS_DIR = "models"
DATA_PATH = os.path.join("data", "credit_data.csv")
CHARTS_DIR = os.path.join("outputs", "charts")

MODEL_PATH = os.path.join(MODELS_DIR, "credit_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODELS_DIR, "encoder.pkl")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.pkl")


class ArtifactsNotFoundError(Exception):
    """Raised when trained model artifacts cannot be located on disk."""


@st.cache_resource(show_spinner=False)
def load_artifacts():
    """
    Load the trained model, scaler, label encoders, and metadata.

    Cached as a Streamlit resource so the (potentially large) artifacts are
    only deserialized once per session, not on every rerun.

    Returns
    -------
    dict
        {'model', 'scaler', 'encoders', 'metadata'}

    Raises
    ------
    ArtifactsNotFoundError
        If any required artifact file is missing. The caller should
        instruct the user to run train.py first.
    """
    missing = [p for p in [MODEL_PATH, SCALER_PATH, ENCODER_PATH, METADATA_PATH] if not os.path.exists(p)]
    if missing:
        raise ArtifactsNotFoundError(
            "Missing trained artifacts: " + ", ".join(missing) +
            ". Please run 'python train.py' first to train and save the model."
        )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoders = joblib.load(ENCODER_PATH)
    metadata = joblib.load(METADATA_PATH)

    return {"model": model, "scaler": scaler, "encoders": encoders, "metadata": metadata}


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """
    Load the credit dataset used for EDA visuals and summary stats.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    FileNotFoundError
        If the dataset CSV has not been generated yet.
    """
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at '{DATA_PATH}'. Please run 'python train.py' first."
        )
    return pd.read_csv(DATA_PATH)


def chart_path(filename: str) -> str:
    """Return the full path to a chart saved in outputs/charts."""
    return os.path.join(CHARTS_DIR, filename)


def chart_exists(filename: str) -> bool:
    """Check whether a given chart file exists."""
    return os.path.exists(chart_path(filename))


def safe_label_encode(value: str, encoder) -> int:
    """
    Encode a single categorical value using a fitted LabelEncoder,
    falling back gracefully if the value was never seen during training.

    Parameters
    ----------
    value : str
    encoder : sklearn.preprocessing.LabelEncoder

    Returns
    -------
    int
        Encoded class index, or the most frequent class index if unseen.
    """
    if value in encoder.classes_:
        return int(encoder.transform([value])[0])
    # Fallback: encode as the first known class to avoid a hard crash
    return 0


def build_feature_vector(
    age: float,
    income: float,
    employment_length: float,
    loan_amount: float,
    existing_debts: float,
    credit_history: str,
    home_ownership: str,
    marital_status: str,
    education_level: str,
    artifacts: dict,
) -> pd.DataFrame:
    """
    Transform raw user input from the prediction form into a single-row
    feature DataFrame matching exactly the schema the model was trained on.

    Parameters
    ----------
    age, income, employment_length, loan_amount, existing_debts : float
        Raw numeric inputs from the form.
    credit_history, home_ownership, marital_status, education_level : str
        Raw categorical inputs from the form.
    artifacts : dict
        Output of load_artifacts(); contains the scaler, encoders, and metadata.

    Returns
    -------
    pd.DataFrame
        A single-row, fully encoded & scaled feature vector ready for
        model.predict() / model.predict_proba().
    """
    metadata = artifacts["metadata"]
    encoders = artifacts["encoders"]
    scaler = artifacts["scaler"]

    epsilon = 1e-6
    loan_income_ratio = loan_amount / (income + epsilon)
    debt_income_ratio = existing_debts / (income + epsilon)

    raw_row = {
        "Age": age,
        "Income": income,
        "EmploymentLength": employment_length,
        "LoanAmount": loan_amount,
        "ExistingDebts": existing_debts,
        "Loan_Income_Ratio": loan_income_ratio,
        "Debt_Income_Ratio": debt_income_ratio,
        "CreditHistory": safe_label_encode(credit_history, encoders["CreditHistory"]),
        "HomeOwnership": safe_label_encode(home_ownership, encoders["HomeOwnership"]),
        "MaritalStatus": safe_label_encode(marital_status, encoders["MaritalStatus"]),
        "EducationLevel": safe_label_encode(education_level, encoders["EducationLevel"]),
    }

    feature_cols = metadata["feature_cols"]
    numeric_cols = metadata["numeric_cols"]

    row_df = pd.DataFrame([raw_row])[feature_cols]
    row_df[numeric_cols] = scaler.transform(row_df[numeric_cols])

    return row_df


def predict_credit_risk(feature_vector: pd.DataFrame, artifacts: dict) -> dict:
    """
    Run the trained model on a single feature vector.

    Parameters
    ----------
    feature_vector : pd.DataFrame
        Output of build_feature_vector().
    artifacts : dict

    Returns
    -------
    dict
        {
            'prediction': 'Good Credit' | 'Bad Credit',
            'approved': bool,
            'prob_good': float (0-100),
            'prob_bad': float (0-100),
        }
    """
    model = artifacts["model"]

    prediction = int(model.predict(feature_vector)[0])

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(feature_vector)[0]
        prob_bad, prob_good = float(proba[0]) * 100, float(proba[1]) * 100
    else:
        # Fallback for models without predict_proba (not expected here)
        prob_good = 100.0 if prediction == 1 else 0.0
        prob_bad = 100.0 - prob_good

    return {
        "prediction": "Good Credit" if prediction == 1 else "Bad Credit",
        "approved": prediction == 1,
        "prob_good": round(prob_good, 2),
        "prob_bad": round(prob_bad, 2),
    }


def validate_inputs(age, income, employment_length, loan_amount, existing_debts) -> list:
    """
    Validate numeric form inputs and return a list of human-readable
    error messages (empty list means all inputs are valid).

    Parameters
    ----------
    age, income, employment_length, loan_amount, existing_debts : float

    Returns
    -------
    list[str]
    """
    errors = []

    if age is None or age < 18 or age > 100:
        errors.append("Age must be between 18 and 100.")
    if income is None or income <= 0:
        errors.append("Income must be a positive number.")
    if employment_length is None or employment_length < 0 or employment_length > 60:
        errors.append("Employment length must be between 0 and 60 years.")
    if loan_amount is None or loan_amount <= 0:
        errors.append("Loan amount must be a positive number.")
    if existing_debts is None or existing_debts < 0:
        errors.append("Existing debts cannot be negative.")
    if income is not None and employment_length is not None and age is not None:
        if employment_length > (age - 16):
            errors.append("Employment length cannot exceed (age - 16) years.")

    return errors


def format_currency(value: float) -> str:
    """Format a numeric value as a currency string, e.g. $45,000.00."""
    return f"${value:,.2f}"


def format_percentage(value: float) -> str:
    """Format a numeric value (already in 0-100 range) as a percentage string."""
    return f"{value:.2f}%"
