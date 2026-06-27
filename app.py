"""
app.py
======
Credit Scoring Model — Streamlit Web Application.

A multi-page dashboard that lets users:
    - Learn about the project (Home)
    - Explore the dataset interactively (EDA)
    - Compare model performance (Model Performance)
    - Get a live credit-risk prediction (Prediction)

Run with:
    streamlit run app.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from utils import (
    load_artifacts,
    load_dataset,
    build_feature_vector,
    predict_credit_risk,
    validate_inputs,
    format_currency,
    format_percentage,
    chart_path,
    chart_exists,
    ArtifactsNotFoundError,
)

# --------------------------------------------------------------------------- #
# Page configuration
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Credit Scoring Model",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_style("whitegrid")

# --------------------------------------------------------------------------- #
# Global CSS for a modern, professional look
# --------------------------------------------------------------------------- #
CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 800;
        color: #1a2c4e;
        margin-bottom: 0rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #5b6b82;
        margin-top: 0.2rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f4f7fb 100%);
        border: 1px solid #e3e8f0;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        box-shadow: 0 2px 10px rgba(20, 30, 60, 0.06);
        text-align: center;
    }
    .metric-card h3 {
        font-size: 0.85rem;
        color: #6b7a90;
        font-weight: 600;
        margin: 0 0 0.3rem 0;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .metric-card p {
        font-size: 1.7rem;
        font-weight: 800;
        color: #1a2c4e;
        margin: 0;
    }
    .section-title {
        font-size: 1.4rem;
        font-weight: 700;
        color: #1a2c4e;
        border-left: 5px solid #2e6fdb;
        padding-left: 0.6rem;
        margin: 1.4rem 0 1rem 0;
    }
    .result-approved {
        background: linear-gradient(135deg, #e6f9ef 0%, #d4f3e3 100%);
        border: 1px solid #34c77b;
        border-radius: 16px;
        padding: 1.6rem;
        text-align: center;
    }
    .result-rejected {
        background: linear-gradient(135deg, #fdeaea 0%, #fbd7d7 100%);
        border: 1px solid #e15555;
        border-radius: 16px;
        padding: 1.6rem;
        text-align: center;
    }
    .result-approved h2 {
        color: #16794a;
        margin: 0;
        font-size: 1.8rem;
    }
    .result-rejected h2 {
        color: #a32f2f;
        margin: 0;
        font-size: 1.8rem;
    }
    .pill {
        display: inline-block;
        padding: 0.25rem 0.8rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        background-color: #eaf1fd;
        color: #2e6fdb;
        margin-right: 0.4rem;
    }
    footer {visibility: hidden;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Reusable UI components
# --------------------------------------------------------------------------- #
def render_metric_card(col, title: str, value: str):
    """Render a single attractive metric card inside a given Streamlit column."""
    col.markdown(
        f"""
        <div class="metric-card">
            <h3>{title}</h3>
            <p>{value}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str):
    """Render a consistent page header with title and subtitle."""
    st.markdown(f'<div class="main-header">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-header">{subtitle}</div>', unsafe_allow_html=True)


def render_section_title(title: str):
    """Render a styled section title."""
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def show_chart_or_warning(filename: str, caption: str = ""):
    """Display a saved chart image, or a helpful warning if it doesn't exist yet."""
    if chart_exists(filename):
        st.image(chart_path(filename), caption=caption)
    else:
        st.warning(
            f"Chart '{filename}' not found. Please run `python train.py` to generate it."
        )


# --------------------------------------------------------------------------- #
# Sidebar navigation
# --------------------------------------------------------------------------- #
def render_sidebar() -> str:
    """Render the sidebar navigation and return the selected page name."""
    st.sidebar.markdown(
        """
        <div style="text-align:center; margin-bottom: 1rem;">
            <span style="font-size:2.4rem;">💳</span>
            <h2 style="margin:0; color:#1a2c4e;">Credit Scoring</h2>
            <p style="color:#6b7a90; font-size:0.85rem;">ML-Powered Risk Assessment</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigate",
        options=["🏠 Home", "📊 EDA", "🤖 Model Performance", "🔮 Prediction"],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        <div style="font-size:0.8rem; color:#6b7a90;">
            <b>Tech Stack</b><br>
            Python · Streamlit · Scikit-Learn<br>
            Pandas · NumPy · Seaborn · Joblib
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("⚠️ Educational project. Not financial advice.")

    return page


# --------------------------------------------------------------------------- #
# PAGE: Home
# --------------------------------------------------------------------------- #
def page_home():
    render_page_header(
        "💳 Credit Scoring Model",
        "An end-to-end Machine Learning application for predicting loan applicant creditworthiness.",
    )

    col1, col2 = st.columns([1.3, 1])

    with col1:
        render_section_title("📌 Project Introduction")
        st.write(
            """
            This application demonstrates a complete **credit risk assessment system**
            built with Machine Learning. It analyzes an applicant's financial and
            personal information to predict whether they are likely to be a
            **Good Credit** risk (loan approved) or a **Bad Credit** risk (loan rejected).

            The project covers the full ML lifecycle: data cleaning, feature engineering,
            exploratory data analysis, model training & comparison, and deployment as an
            interactive web application.
            """
        )

        render_section_title("🎯 Problem Statement")
        st.write(
            """
            Financial institutions need to assess the credit risk of loan applicants
            quickly and consistently. Manual underwriting is slow, costly, and prone to
            inconsistency. This project builds a **supervised classification model**
            that learns patterns from historical applicant data — income, debts,
            employment history, credit history, and demographics — to automatically
            flag high-risk applicants and support faster, data-driven lending decisions.
            """
        )

    with col2:
        render_section_title("🛠️ Technologies Used")
        tech_items = [
            "🐍 Python", "📊 Streamlit", "🐼 Pandas", "🔢 NumPy",
            "📈 Matplotlib", "🎨 Seaborn", "🤖 Scikit-Learn", "💾 Joblib",
        ]
        pills_html = "".join([f'<span class="pill">{item}</span>' for item in tech_items])
        st.markdown(f"<div style='line-height:2.4;'>{pills_html}</div>", unsafe_allow_html=True)

        render_section_title("📁 Dataset Information")
        try:
            df = load_dataset()
            n_rows, n_cols = df.shape
            good_pct = (df["CreditRisk"] == "Good Credit").mean() * 100

            c1, c2 = st.columns(2)
            render_metric_card(c1, "Total Records", f"{n_rows:,}")
            render_metric_card(c2, "Features", f"{n_cols - 1}")
            st.write("")
            c3, c4 = st.columns(2)
            render_metric_card(c3, "Good Credit", f"{good_pct:.1f}%")
            render_metric_card(c4, "Bad Credit", f"{100 - good_pct:.1f}%")

            st.write("")
            st.write(
                """
                The dataset follows the structure of the **German Credit Dataset**,
                containing applicant demographics (age, marital status, education),
                financial details (income, existing debts, loan amount), and credit
                history — used to predict overall credit risk.
                """
            )
        except FileNotFoundError as exc:
            st.error(str(exc))

    st.markdown("---")
    render_section_title("🧭 How to Use This App")
    steps = st.columns(4)
    step_texts = [
        ("📊", "EDA", "Explore data distributions, correlations, and summary statistics."),
        ("🤖", "Model Performance", "Compare Logistic Regression, Decision Tree & Random Forest."),
        ("🔮", "Prediction", "Fill in applicant details to get an instant credit decision."),
        ("📈", "Insights", "Review feature importance to understand key risk drivers."),
    ]
    for col, (icon, title, desc) in zip(steps, step_texts):
        col.markdown(
            f"""
            <div class="metric-card" style="text-align:left; min-height:140px;">
                <h3>{icon} {title}</h3>
                <p style="font-size:0.85rem; font-weight:400; color:#445; line-height:1.4;">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------- #
# PAGE: EDA
# --------------------------------------------------------------------------- #
def page_eda():
    render_page_header(
        "📊 Exploratory Data Analysis",
        "Interactive insights into the credit applicant dataset.",
    )

    try:
        df = load_dataset()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    render_section_title("🔍 Data Summary")
    c1, c2, c3, c4 = st.columns(4)
    render_metric_card(c1, "Rows", f"{df.shape[0]:,}")
    render_metric_card(c2, "Columns", f"{df.shape[1]}")
    render_metric_card(c3, "Duplicates", f"{df.duplicated().sum()}")
    render_metric_card(c4, "Missing Cells", f"{df.isnull().sum().sum()}")

    with st.expander("📄 View Raw Data Sample"):
        st.dataframe(df.head(20), use_container_width=True)

    with st.expander("📈 Statistical Summary (Numeric Features)"):
        st.dataframe(df.describe().T, use_container_width=True)

    render_section_title("🧩 Missing Value Analysis")
    missing_counts = df.isnull().sum()
    missing_df = pd.DataFrame(
        {"Column": missing_counts.index, "Missing Values": missing_counts.values}
    )
    missing_df["% Missing"] = (missing_df["Missing Values"] / len(df) * 100).round(2)
    missing_df = missing_df[missing_df["Missing Values"] >= 0].sort_values(
        "Missing Values", ascending=False
    )

    col_a, col_b = st.columns([1, 1.3])
    with col_a:
        st.dataframe(missing_df, use_container_width=True, hide_index=True)
    with col_b:
        if missing_df["Missing Values"].sum() > 0:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.barh(missing_df["Column"], missing_df["Missing Values"], color="#e67e22")
            ax.set_xlabel("Missing Count")
            ax.set_title("Missing Values by Column")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.success("No missing values detected in the raw dataset (note: train.py imputes any present).")

    render_section_title("🎯 Class Distribution")
    col1, col2 = st.columns([1, 1.3])
    with col1:
        class_counts = df["CreditRisk"].value_counts()
        st.dataframe(class_counts.rename("Count"), use_container_width=True)
        st.caption(
            f"Good Credit: {class_counts.get('Good Credit', 0)} | "
            f"Bad Credit: {class_counts.get('Bad Credit', 0)}"
        )
    with col2:
        show_chart_or_warning("class_distribution.png")

    render_section_title("🔗 Correlation Heatmap")
    show_chart_or_warning(
        "correlation_heatmap.png",
        caption="Correlation between numeric financial features.",
    )

    render_section_title("📐 Feature Distributions")
    tab1, tab2, tab3 = st.tabs(["Age", "Income", "Loan Amount"])
    with tab1:
        show_chart_or_warning("age_distribution.png")
        st.bar_chart(df["Age"].value_counts(bins=10).sort_index())
    with tab2:
        show_chart_or_warning("income_distribution.png")
    with tab3:
        show_chart_or_warning("loan_amount_distribution.png")

    render_section_title("🧮 Interactive Exploration")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c != "CreditRisk"]

    c1, c2 = st.columns(2)
    with c1:
        x_axis = st.selectbox("Select numeric feature (X-axis)", numeric_cols, index=0)
    with c2:
        group_by = st.selectbox("Group by category", ["CreditRisk"] + cat_cols, index=0)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=df, x=group_by, y=x_axis, ax=ax, palette="Set2")
    ax.set_title(f"{x_axis} distribution by {group_by}")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# PAGE: Model Performance
# --------------------------------------------------------------------------- #
def page_model_performance():
    render_page_header(
        "🤖 Model Performance",
        "Comparison of Logistic Regression, Decision Tree, and Random Forest classifiers.",
    )

    try:
        artifacts = load_artifacts()
    except ArtifactsNotFoundError as exc:
        st.error(str(exc))
        return

    metadata = artifacts["metadata"]
    metrics_summary = pd.DataFrame(metadata["metrics_summary"])
    best_model_name = metadata["best_model_name"]

    render_section_title("🏆 Best Model")
    best_row = metrics_summary[metrics_summary["Model"] == best_model_name].iloc[0]

    c1, c2, c3, c4, c5 = st.columns(5)
    render_metric_card(c1, "Selected Model", best_model_name)
    render_metric_card(c2, "Accuracy", format_percentage(best_row["Accuracy"] * 100))
    render_metric_card(c3, "Precision", format_percentage(best_row["Precision"] * 100))
    render_metric_card(c4, "Recall", format_percentage(best_row["Recall"] * 100))
    render_metric_card(c5, "F1 Score", format_percentage(best_row["F1 Score"] * 100))

    st.write("")
    render_section_title("📊 Accuracy & Metric Comparison")

    col1, col2 = st.columns([1.2, 1])
    with col1:
        display_df = metrics_summary.copy()
        for col in ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]:
            display_df[col] = (display_df[col] * 100).round(2)
        st.dataframe(
            display_df.style.highlight_max(
                subset=["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
                color="#d4f3e3",
            ),
            use_container_width=True,
            hide_index=True,
        )

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4.2))
        plot_df = metrics_summary.set_index("Model")[["Accuracy", "F1 Score", "ROC-AUC"]]
        plot_df.plot(kind="bar", ax=ax, color=["#2e6fdb", "#34c77b", "#e67e22"])
        ax.set_ylabel("Score")
        ax.set_title("Model Comparison")
        ax.legend(loc="lower right", fontsize=8)
        plt.xticks(rotation=20, ha="right")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    render_section_title("🧮 Confusion Matrix")
    model_tabs = st.tabs(metrics_summary["Model"].tolist())
    for tab, model_name in zip(model_tabs, metrics_summary["Model"].tolist()):
        with tab:
            safe_name = model_name.lower().replace(" ", "_")
            show_chart_or_warning(f"confusion_matrix_{safe_name}.png")

    render_section_title("📈 ROC Curve Comparison")
    show_chart_or_warning("roc_curve_comparison.png")

    render_section_title("⭐ Feature Importance")
    show_chart_or_warning(
        "feature_importance.png",
        caption=f"Feature importance for the selected best model ({best_model_name}).",
    )


# --------------------------------------------------------------------------- #
# PAGE: Prediction
# --------------------------------------------------------------------------- #
def page_prediction():
    render_page_header(
        "🔮 Credit Risk Prediction",
        "Fill in the applicant's details below to get an instant credit decision.",
    )

    try:
        artifacts = load_artifacts()
    except ArtifactsNotFoundError as exc:
        st.error(str(exc))
        return

    encoders = artifacts["encoders"]

    render_section_title("📝 Applicant Information")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)
            income = st.number_input(
                "Annual Income ($)", min_value=0.0, value=45000.0, step=500.0, format="%.2f"
            )
            employment_length = st.number_input(
                "Employment Length (years)", min_value=0, max_value=60, value=5, step=1
            )

        with col2:
            loan_amount = st.number_input(
                "Loan Amount ($)", min_value=0.0, value=10000.0, step=500.0, format="%.2f"
            )
            existing_debts = st.number_input(
                "Existing Debts ($)", min_value=0.0, value=2000.0, step=100.0, format="%.2f"
            )
            credit_history = st.selectbox(
                "Credit History", options=list(encoders["CreditHistory"].classes_)
            )

        with col3:
            home_ownership = st.selectbox(
                "Home Ownership", options=list(encoders["HomeOwnership"].classes_)
            )
            marital_status = st.selectbox(
                "Marital Status", options=list(encoders["MaritalStatus"].classes_)
            )
            education_level = st.selectbox(
                "Education Level", options=list(encoders["EducationLevel"].classes_)
            )

        st.write("")
        submitted = st.form_submit_button("🔍 Predict Credit Risk", use_container_width=True)

    if submitted:
        errors = validate_inputs(age, income, employment_length, loan_amount, existing_debts)

        if errors:
            for err in errors:
                st.error(f"⚠️ {err}")
            return

        try:
            feature_vector = build_feature_vector(
                age=age,
                income=income,
                employment_length=employment_length,
                loan_amount=loan_amount,
                existing_debts=existing_debts,
                credit_history=credit_history,
                home_ownership=home_ownership,
                marital_status=marital_status,
                education_level=education_level,
                artifacts=artifacts,
            )
            result = predict_credit_risk(feature_vector, artifacts)
        except Exception as exc:  # noqa: BLE001
            st.error(f"An error occurred while generating the prediction: {exc}")
            return

        st.markdown("---")
        render_section_title("📋 Prediction Result")

        result_col, prob_col = st.columns([1, 1.2])

        with result_col:
            if result["approved"]:
                st.markdown(
                    f"""
                    <div class="result-approved">
                        <h2>✅ Good Credit</h2>
                        <p style="margin-top:0.5rem; color:#16794a; font-weight:600;">Loan Approved</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="result-rejected">
                        <h2>❌ Bad Credit</h2>
                        <p style="margin-top:0.5rem; color:#a32f2f; font-weight:600;">Loan Rejected</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with prob_col:
            st.write("**Prediction Probability**")
            st.progress(int(result["prob_good"]))
            c1, c2 = st.columns(2)
            render_metric_card(c1, "Good Credit Probability", format_percentage(result["prob_good"]))
            render_metric_card(c2, "Bad Credit Probability", format_percentage(result["prob_bad"]))

            fig, ax = plt.subplots(figsize=(5, 3))
            bars = ax.bar(
                ["Good Credit", "Bad Credit"],
                [result["prob_good"], result["prob_bad"]],
                color=["#34c77b", "#e15555"],
            )
            ax.set_ylim(0, 100)
            ax.set_ylabel("Probability (%)")
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2, height + 1.5,
                    f"{height:.1f}%", ha="center", fontweight="bold"
                )
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("---")
        render_section_title("🧾 Applicant Summary")
        summary_df = pd.DataFrame(
            {
                "Field": [
                    "Age", "Income", "Employment Length", "Loan Amount", "Existing Debts",
                    "Loan-to-Income Ratio", "Debt-to-Income Ratio", "Credit History",
                    "Home Ownership", "Marital Status", "Education Level",
                ],
                "Value": [
                    f"{age} years",
                    format_currency(income),
                    f"{employment_length} years",
                    format_currency(loan_amount),
                    format_currency(existing_debts),
                    f"{(loan_amount / income):.2f}",
                    f"{(existing_debts / income):.2f}",
                    credit_history,
                    home_ownership,
                    marital_status,
                    education_level,
                ],
            }
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        st.caption(
            "⚠️ This prediction is generated by a machine learning model trained on "
            "synthetic/sample data for educational purposes and should not be used "
            "for real lending decisions."
        )


# --------------------------------------------------------------------------- #
# Main router
# --------------------------------------------------------------------------- #
def main():
    """Application entry point: render sidebar and route to the selected page."""
    page = render_sidebar()

    if page == "🏠 Home":
        page_home()
    elif page == "📊 EDA":
        page_eda()
    elif page == "🤖 Model Performance":
        page_model_performance()
    elif page == "🔮 Prediction":
        page_prediction()


if __name__ == "__main__":
    main()
