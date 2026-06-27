"""
train.py
========
End-to-end training pipeline for the Credit Scoring Model project.

This script performs:
    1. Dataset loading / synthetic generation (German-Credit-style schema)
    2. Data cleaning (missing values, duplicates, outliers)
    3. Feature engineering
    4. Encoding & scaling
    5. Exploratory Data Analysis (charts saved to outputs/charts)
    6. Model training (Logistic Regression, Decision Tree, Random Forest)
    7. Model evaluation & comparison
    8. Saving the best model, scaler, and encoders with Joblib

Run with:
    python train.py
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # Headless backend so charts can be saved without a display
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Global configuration / constants
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
DATA_DIR = "data"
MODELS_DIR = "models"
OUTPUTS_DIR = os.path.join("outputs", "charts")
DATA_PATH = os.path.join(DATA_DIR, "credit_data.csv")

NUMERIC_FEATURES = [
    "Age",
    "Income",
    "EmploymentLength",
    "LoanAmount",
    "ExistingDebts",
    "Loan_Income_Ratio",
    "Debt_Income_Ratio",
]

CATEGORICAL_FEATURES = [
    "CreditHistory",
    "HomeOwnership",
    "MaritalStatus",
    "EducationLevel",
]

TARGET_COLUMN = "CreditRisk"  # 1 = Good Credit, 0 = Bad Credit

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110


# --------------------------------------------------------------------------- #
# Utility: ensure required directories exist
# --------------------------------------------------------------------------- #
def ensure_directories():
    """Create the data/models/outputs folder structure if it does not exist."""
    for directory in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR]:
        os.makedirs(directory, exist_ok=True)


# --------------------------------------------------------------------------- #
# Step 1: Dataset loading / generation
# --------------------------------------------------------------------------- #
def generate_synthetic_dataset(n_samples: int = 1500, save_path: str = DATA_PATH) -> pd.DataFrame:
    """
    Generate a realistic, German-Credit-style synthetic dataset.

    The German Credit Dataset (UCI / Kaggle) is not bundled with this
    repository (license & download restrictions), so a statistically
    realistic synthetic dataset with an equivalent schema is generated here.
    If a real dataset is placed at data/credit_data.csv with matching column
    names, load_dataset() will use that file instead.

    Parameters
    ----------
    n_samples : int
        Number of synthetic records to generate.
    save_path : str
        Where to persist the generated CSV.

    Returns
    -------
    pd.DataFrame
        The generated dataset.
    """
    rng = np.random.default_rng(RANDOM_STATE)

    age = rng.integers(18, 75, n_samples).astype(float)
    income = rng.normal(45000, 18000, n_samples)
    income = np.clip(income, 5000, None)
    employment_length = rng.integers(0, 40, n_samples).astype(float)
    loan_amount = rng.normal(15000, 9000, n_samples)
    loan_amount = np.clip(loan_amount, 500, None)
    existing_debts = rng.normal(5000, 4000, n_samples)
    existing_debts = np.clip(existing_debts, 0, None)

    credit_history = rng.choice(
        ["Good", "Average", "Poor", "Critical"], n_samples, p=[0.4, 0.3, 0.2, 0.1]
    )
    home_ownership = rng.choice(
        ["Own", "Rent", "Mortgage", "Other"], n_samples, p=[0.35, 0.35, 0.25, 0.05]
    )
    marital_status = rng.choice(
        ["Single", "Married", "Divorced", "Widowed"], n_samples, p=[0.4, 0.4, 0.15, 0.05]
    )
    education_level = rng.choice(
        ["High School", "Bachelor", "Master", "PhD"], n_samples, p=[0.35, 0.35, 0.2, 0.1]
    )

    # Inject a small amount of missingness to simulate real-world data
    nan_mask_income = rng.choice([True, False], n_samples, p=[0.03, 0.97])
    nan_mask_employment = rng.choice([True, False], n_samples, p=[0.02, 0.98])
    income[nan_mask_income] = np.nan
    employment_length[nan_mask_employment] = np.nan

    df = pd.DataFrame(
        {
            "Age": age,
            "Income": income,
            "EmploymentLength": employment_length,
            "LoanAmount": loan_amount,
            "CreditHistory": credit_history,
            "HomeOwnership": home_ownership,
            "ExistingDebts": existing_debts,
            "MaritalStatus": marital_status,
            "EducationLevel": education_level,
        }
    )

    # Inject duplicate rows to simulate real-world data quality issues
    duplicate_rows = df.sample(frac=0.01, random_state=RANDOM_STATE)
    df = pd.concat([df, duplicate_rows], ignore_index=True)

    # Build a credit-risk score from a weighted combination of signals,
    # then convert it into a binary Good/Bad credit label.
    history_score_map = {"Good": 1.0, "Average": 0.5, "Poor": -0.5, "Critical": -1.2}
    history_score = df["CreditHistory"].map(history_score_map)

    debt_income_ratio = df["ExistingDebts"] / df["Income"].replace(0, np.nan)
    loan_income_ratio = df["LoanAmount"] / df["Income"].replace(0, np.nan)

    risk_score = (
        0.000025 * df["Income"].fillna(df["Income"].median())
        + 0.04 * df["EmploymentLength"].fillna(df["EmploymentLength"].median())
        - 1.8 * debt_income_ratio.fillna(debt_income_ratio.median())
        - 1.2 * loan_income_ratio.fillna(loan_income_ratio.median())
        + 1.5 * history_score
        + rng.normal(0, 0.6, len(df))  # noise term
    )

    threshold = np.median(risk_score)
    df[TARGET_COLUMN] = np.where(risk_score >= threshold, "Good Credit", "Bad Credit")

    ensure_directories()
    df.to_csv(save_path, index=False)
    return df


def load_dataset() -> pd.DataFrame:
    """
    Load the credit dataset from disk if available, otherwise generate
    a synthetic one with the same schema.

    Returns
    -------
    pd.DataFrame
        Raw (uncleaned) dataset.
    """
    if os.path.exists(DATA_PATH):
        try:
            df = pd.read_csv(DATA_PATH)
            required_cols = {
                "Age",
                "Income",
                "EmploymentLength",
                "LoanAmount",
                "CreditHistory",
                "HomeOwnership",
                "ExistingDebts",
                "MaritalStatus",
                "EducationLevel",
                TARGET_COLUMN,
            }
            if required_cols.issubset(df.columns):
                print(f"Loaded existing dataset from {DATA_PATH} ({len(df)} rows).")
                return df
            print("Existing dataset schema mismatch. Regenerating synthetic dataset.")
        except Exception as exc:  # noqa: BLE001
            print(f"Could not read existing dataset ({exc}). Regenerating synthetic dataset.")

    print("Generating synthetic German-Credit-style dataset...")
    return generate_synthetic_dataset()


# --------------------------------------------------------------------------- #
# Step 2: Data preprocessing
# --------------------------------------------------------------------------- #
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values.

    Numeric columns -> median imputation.
    Categorical columns -> mode imputation.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with no missing values.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=["object"]).columns

    for col in numeric_cols:
        if df[col].isnull().any():
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)

    for col in categorical_cols:
        if df[col].isnull().any():
            mode_value = df[col].mode(dropna=True)
            fill_value = mode_value.iloc[0] if not mode_value.empty else "Unknown"
            df[col] = df[col].fillna(fill_value)

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows from the dataset."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    print(f"Removed {removed} duplicate rows.")
    return df


def handle_outliers_iqr(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Detect and cap outliers in the given numeric columns using the
    Interquartile Range (IQR) method. Values outside
    [Q1 - 1.5*IQR, Q3 + 1.5*IQR] are clipped (capped) to the boundary
    rather than dropped, to preserve dataset size.

    Parameters
    ----------
    df : pd.DataFrame
    columns : list
        Numeric column names to check for outliers.

    Returns
    -------
    pd.DataFrame
        DataFrame with outliers capped.
    """
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            continue
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        n_outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        if n_outliers > 0:
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
            print(f"Capped {n_outliers} outliers in '{col}'.")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create engineered financial ratio features:
        Loan_Income_Ratio = LoanAmount / Income
        Debt_Income_Ratio = ExistingDebts / Income

    A small epsilon is added to the denominator to avoid division by zero.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with new engineered columns.
    """
    df = df.copy()
    epsilon = 1e-6
    df["Loan_Income_Ratio"] = df["LoanAmount"] / (df["Income"] + epsilon)
    df["Debt_Income_Ratio"] = df["ExistingDebts"] / (df["Income"] + epsilon)
    return df


def encode_categorical_features(df: pd.DataFrame, categorical_cols: list, fit_encoders: bool = True, encoders: dict = None):
    """
    Encode categorical variables using Label Encoding.

    Label Encoding (rather than One-Hot) is used so that the resulting
    feature matrix has a stable, fixed shape that matches exactly what the
    Streamlit prediction form will submit -- this keeps the inference
    pipeline simple and robust.

    Parameters
    ----------
    df : pd.DataFrame
    categorical_cols : list
        Names of categorical columns to encode.
    fit_encoders : bool
        If True, fit new LabelEncoders. If False, reuse provided encoders.
    encoders : dict, optional
        Dictionary of {column_name: fitted LabelEncoder}, required when
        fit_encoders is False.

    Returns
    -------
    (pd.DataFrame, dict)
        Encoded dataframe and the dictionary of fitted encoders.
    """
    df = df.copy()
    if encoders is None:
        encoders = {}

    for col in categorical_cols:
        if fit_encoders:
            encoder = LabelEncoder()
            df[col] = encoder.fit_transform(df[col].astype(str))
            encoders[col] = encoder
        else:
            encoder = encoders[col]
            # Handle unseen categories gracefully at inference time
            df[col] = df[col].astype(str).map(
                lambda val, enc=encoder: enc.transform([val])[0]
                if val in enc.classes_
                else -1
            )
    return df, encoders


def scale_numeric_features(df: pd.DataFrame, numeric_cols: list, fit_scaler: bool = True, scaler: StandardScaler = None):
    """
    Standardize numeric features using StandardScaler (zero mean, unit variance).

    Parameters
    ----------
    df : pd.DataFrame
    numeric_cols : list
    fit_scaler : bool
        If True, fit a new scaler. If False, use the provided fitted scaler.
    scaler : StandardScaler, optional

    Returns
    -------
    (pd.DataFrame, StandardScaler)
    """
    df = df.copy()
    if fit_scaler:
        scaler = StandardScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    else:
        df[numeric_cols] = scaler.transform(df[numeric_cols])
    return df, scaler


def preprocess_pipeline(df: pd.DataFrame):
    """
    Run the full preprocessing pipeline on the raw dataset:
        1. Handle missing values
        2. Remove duplicates
        3. Handle outliers (IQR)
        4. Feature engineering
        5. Encode categoricals
        6. Scale numerics

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset including target column.

    Returns
    -------
    dict
        Dictionary containing the processed feature matrix (X), target (y),
        fitted encoders, fitted scaler, and the cleaned dataframe (for EDA).
    """
    print("\n--- Starting preprocessing pipeline ---")

    df_clean = handle_missing_values(df)
    df_clean = remove_duplicates(df_clean)

    base_numeric_cols = ["Age", "Income", "EmploymentLength", "LoanAmount", "ExistingDebts"]
    df_clean = handle_outliers_iqr(df_clean, base_numeric_cols)

    df_clean = engineer_features(df_clean)

    # Encode target: Good Credit -> 1, Bad Credit -> 0
    target_encoder = LabelEncoder()
    df_clean["CreditRisk_encoded"] = target_encoder.fit_transform(df_clean[TARGET_COLUMN])
    # Ensure 'Good Credit' maps to 1 for interpretability
    if target_encoder.classes_[1] != "Good Credit":
        # Flip mapping so Good Credit == 1
        df_clean["CreditRisk_encoded"] = 1 - df_clean["CreditRisk_encoded"]

    df_encoded, fitted_encoders = encode_categorical_features(
        df_clean, CATEGORICAL_FEATURES, fit_encoders=True
    )

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df_encoded[feature_cols].copy()
    y = df_encoded["CreditRisk_encoded"].copy()

    X_scaled, fitted_scaler = scale_numeric_features(X, NUMERIC_FEATURES, fit_scaler=True)

    print("--- Preprocessing complete ---\n")

    return {
        "X": X_scaled,
        "y": y,
        "encoders": fitted_encoders,
        "scaler": fitted_scaler,
        "clean_df": df_clean,  # human-readable cleaned data, used for EDA
        "feature_cols": feature_cols,
    }


# --------------------------------------------------------------------------- #
# Step 3: Exploratory Data Analysis (charts saved to outputs/charts)
# --------------------------------------------------------------------------- #
def plot_class_distribution(df: pd.DataFrame, save_dir: str = OUTPUTS_DIR):
    """Bar chart of Good Credit vs Bad Credit counts."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    counts = df[TARGET_COLUMN].value_counts()
    colors = ["#2ecc71" if label == "Good Credit" else "#e74c3c" for label in counts.index]
    ax.bar(counts.index, counts.values, color=colors)
    ax.set_title("Class Distribution: Good vs Bad Credit", fontsize=13, fontweight="bold")
    ax.set_xlabel("Credit Risk Class")
    ax.set_ylabel("Number of Applicants")
    for i, v in enumerate(counts.values):
        ax.text(i, v + max(counts.values) * 0.01, str(v), ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "class_distribution.png"))
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, numeric_cols: list, save_dir: str = OUTPUTS_DIR):
    """Correlation heatmap of numeric features."""
    fig, ax = plt.subplots(figsize=(8, 6.5))
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, linewidths=0.5)
    ax.set_title("Correlation Heatmap of Numeric Features", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "correlation_heatmap.png"))
    plt.close(fig)


def plot_age_distribution(df: pd.DataFrame, save_dir: str = OUTPUTS_DIR):
    """Histogram of applicant age."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.histplot(df["Age"], bins=25, kde=True, color="#3498db", ax=ax)
    ax.set_title("Age Distribution of Applicants", fontsize=13, fontweight="bold")
    ax.set_xlabel("Age")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "age_distribution.png"))
    plt.close(fig)


def plot_income_distribution(df: pd.DataFrame, save_dir: str = OUTPUTS_DIR):
    """Histogram of applicant income."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.histplot(df["Income"], bins=25, kde=True, color="#9b59b6", ax=ax)
    ax.set_title("Income Distribution of Applicants", fontsize=13, fontweight="bold")
    ax.set_xlabel("Income")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "income_distribution.png"))
    plt.close(fig)


def plot_loan_amount_distribution(df: pd.DataFrame, save_dir: str = OUTPUTS_DIR):
    """Histogram of loan amount."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.histplot(df["LoanAmount"], bins=25, kde=True, color="#e67e22", ax=ax)
    ax.set_title("Loan Amount Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Loan Amount")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "loan_amount_distribution.png"))
    plt.close(fig)


def plot_feature_importance(model, feature_names: list, save_dir: str = OUTPUTS_DIR):
    """
    Bar chart of feature importances for tree-based models, or absolute
    coefficient magnitudes for linear models.
    """
    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        plt.close(fig)
        return

    importance_df = pd.DataFrame(
        {"Feature": feature_names, "Importance": importances}
    ).sort_values("Importance", ascending=True)

    ax.barh(importance_df["Feature"], importance_df["Importance"], color="#16a085")
    ax.set_title("Feature Importance (Best Model)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "feature_importance.png"))
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, model_name: str, save_dir: str = OUTPUTS_DIR):
    """Confusion matrix heatmap for a given model's predictions."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Bad Credit", "Good Credit"],
        yticklabels=["Bad Credit", "Good Credit"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    fig.savefig(os.path.join(save_dir, f"confusion_matrix_{safe_name}.png"))
    plt.close(fig)


def plot_roc_curves(models_results: dict, X_test, y_test, save_dir: str = OUTPUTS_DIR):
    """Combined ROC curve plot for all trained models."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    for model_name, result in models_results.items():
        model = result["model"]
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_proba = model.decision_function(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_score = result["metrics"]["ROC-AUC"]
        ax.plot(fpr, tpr, label=f"{model_name} (AUC = {auc_score:.3f})", linewidth=2)

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
    ax.set_title("ROC Curve Comparison", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "roc_curve_comparison.png"))
    plt.close(fig)


def run_eda(clean_df: pd.DataFrame, numeric_cols: list):
    """Generate and save all EDA charts to the outputs/charts directory."""
    print("Generating EDA visualizations...")
    plot_class_distribution(clean_df)
    plot_correlation_heatmap(clean_df, numeric_cols)
    plot_age_distribution(clean_df)
    plot_income_distribution(clean_df)
    plot_loan_amount_distribution(clean_df)
    print(f"EDA charts saved to '{OUTPUTS_DIR}'.\n")


# --------------------------------------------------------------------------- #
# Step 4: Model training & evaluation
# --------------------------------------------------------------------------- #
def get_candidate_models() -> dict:
    """Return a dictionary of candidate models to train and compare."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=10, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=RANDOM_STATE
        ),
    }


def evaluate_model(model, X_test, y_test) -> dict:
    """
    Compute standard classification metrics for a fitted model.

    Returns
    -------
    dict
        Accuracy, Precision, Recall, F1 Score, ROC-AUC, and predictions.
    """
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_proba = model.decision_function(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }
    return metrics, y_pred


def train_and_compare_models(X, y) -> dict:
    """
    Train Logistic Regression, Decision Tree, and Random Forest classifiers,
    evaluate them, and select the best model based on F1 Score (a balanced
    metric for binary credit-risk classification).

    Parameters
    ----------
    X : pd.DataFrame
    y : pd.Series

    Returns
    -------
    dict
        Full results including the best model name, fitted estimator,
        per-model metrics, and the train/test split used for evaluation.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    candidates = get_candidate_models()
    results = {}

    print("--- Training & evaluating models ---")
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        metrics, y_pred = evaluate_model(model, X_test, y_test)
        results[name] = {"model": model, "metrics": metrics, "y_pred": y_pred}

        print(f"\n{name}:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.4f}")

        plot_confusion_matrix(y_test, y_pred, name)

    # Select best model by F1 Score
    best_model_name = max(results, key=lambda k: results[k]["metrics"]["F1 Score"])
    best_model = results[best_model_name]["model"]

    print(f"\n>>> Best model selected: {best_model_name} (highest F1 Score) <<<\n")

    plot_roc_curves(results, X_test, y_test)
    plot_feature_importance(best_model, list(X.columns))

    return {
        "results": results,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "X_test": X_test,
        "y_test": y_test,
    }


def build_metrics_summary_table(results: dict) -> pd.DataFrame:
    """Build a tidy comparison table of all model metrics."""
    rows = []
    for name, result in results.items():
        row = {"Model": name}
        row.update(result["metrics"])
        rows.append(row)
    summary_df = pd.DataFrame(rows).sort_values("F1 Score", ascending=False).reset_index(drop=True)
    return summary_df


# --------------------------------------------------------------------------- #
# Step 5: Persisting artifacts
# --------------------------------------------------------------------------- #
def save_artifacts(best_model, scaler, encoders, feature_cols, metrics_summary, best_model_name):
    """
    Persist the trained model, scaler, encoders, and metadata to the
    models/ directory using Joblib.
    """
    ensure_directories()

    joblib.dump(best_model, os.path.join(MODELS_DIR, "credit_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(encoders, os.path.join(MODELS_DIR, "encoder.pkl"))

    metadata = {
        "feature_cols": feature_cols,
        "numeric_cols": NUMERIC_FEATURES,
        "categorical_cols": CATEGORICAL_FEATURES,
        "best_model_name": best_model_name,
        "metrics_summary": metrics_summary.to_dict(orient="records"),
    }
    joblib.dump(metadata, os.path.join(MODELS_DIR, "metadata.pkl"))

    metrics_summary.to_csv(os.path.join(OUTPUTS_DIR, "model_comparison.csv"), index=False)

    print(f"Saved model      -> {os.path.join(MODELS_DIR, 'credit_model.pkl')}")
    print(f"Saved scaler     -> {os.path.join(MODELS_DIR, 'scaler.pkl')}")
    print(f"Saved encoders   -> {os.path.join(MODELS_DIR, 'encoder.pkl')}")
    print(f"Saved metadata   -> {os.path.join(MODELS_DIR, 'metadata.pkl')}")


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def main():
    """Run the full training pipeline end-to-end."""
    try:
        ensure_directories()

        # 1. Load data
        raw_df = load_dataset()

        # 2. Preprocess
        processed = preprocess_pipeline(raw_df)

        # 3. EDA
        run_eda(processed["clean_df"], NUMERIC_FEATURES[:5])  # base numeric cols for clean readability

        # 4. Train & compare models
        training_output = train_and_compare_models(processed["X"], processed["y"])

        # 5. Metrics summary
        metrics_summary = build_metrics_summary_table(training_output["results"])
        print("\n--- Model Comparison Summary ---")
        print(metrics_summary.to_string(index=False))

        # 6. Save artifacts
        save_artifacts(
            best_model=training_output["best_model"],
            scaler=processed["scaler"],
            encoders=processed["encoders"],
            feature_cols=processed["feature_cols"],
            metrics_summary=metrics_summary,
            best_model_name=training_output["best_model_name"],
        )

        print("\nTraining pipeline completed successfully.")

    except Exception as exc:  # noqa: BLE001
        print(f"An error occurred during training: {exc}")
        raise


if __name__ == "__main__":
    main()
