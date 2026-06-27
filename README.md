# 💳 Credit Scoring Model

An end-to-end **Machine Learning web application** that predicts whether a loan applicant is a **Good Credit** or **Bad Credit** risk, built with Python, Scikit-Learn, and Streamlit.

---

## 📌 Project Overview

Financial institutions need fast, consistent, and data-driven ways to assess loan applicant risk. This project implements a complete credit-risk classification pipeline — from raw data to a deployed interactive dashboard — covering:

- Data cleaning (missing values, duplicates, outliers)
- Feature engineering (financial ratios)
- Exploratory Data Analysis (EDA) with saved visualizations
- Training and comparing three classification models
- Model evaluation using Accuracy, Precision, Recall, F1 Score, and ROC-AUC
- Persisting the best model with Joblib
- A multi-page Streamlit dashboard for exploration and live predictions

The dataset follows the schema of the well-known **German Credit Dataset** (UCI / Kaggle). A statistically realistic synthetic dataset with the same schema is generated automatically by `train.py` so the project runs out-of-the-box; you can swap in the real German Credit Dataset (or any dataset with matching columns) by placing it at `data/credit_data.csv`.

---

## 🛠️ Tech Stack

| Category          | Tools                                  |
|--------------------|-----------------------------------------|
| Language           | Python 3.9+                            |
| Web Framework      | Streamlit                              |
| Data Processing    | Pandas, NumPy                          |
| Visualization       | Matplotlib, Seaborn                    |
| Machine Learning    | Scikit-Learn                           |
| Model Persistence  | Joblib                                 |

---

## 📁 Project Structure

```
CreditScoringApp/
├── data/
│   └── credit_data.csv          # Dataset (auto-generated on first run)
│
├── models/
│   ├── credit_model.pkl         # Best trained model
│   ├── scaler.pkl                # Fitted StandardScaler
│   ├── encoder.pkl               # Fitted LabelEncoders (dict)
│   └── metadata.pkl              # Feature schema + metrics summary
│
├── outputs/
│   └── charts/                   # All EDA & evaluation charts (PNG)
│
├── notebooks/
│   └── EDA.ipynb                 # Standalone exploratory analysis notebook
│
├── app.py                        # Streamlit multi-page web application
├── train.py                      # Full training pipeline (run this first)
├── utils.py                      # Shared preprocessing & prediction helpers
├── requirements.txt              # Python dependencies
├── README.md
└── .gitignore
```

---

## 🚀 Installation & Setup

### 1. Clone or download the project
```bash
git clone <your-repo-url>
cd CreditScoringApp
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the model
This generates the dataset (if not already present), runs the full preprocessing/EDA/training pipeline, and saves all model artifacts.
```bash
python train.py
```

You should see console output for each pipeline stage, ending with:
```
Saved model      -> models/credit_model.pkl
Saved scaler     -> models/scaler.pkl
Saved encoders   -> models/encoder.pkl
Saved metadata   -> models/metadata.pkl
Training pipeline completed successfully.
```

### 5. Launch the Streamlit app
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## 📊 Dataset Information

| Feature              | Description                                         | Type        |
|-----------------------|------------------------------------------------------|-------------|
| `Age`                 | Applicant's age in years                              | Numeric     |
| `Income`              | Annual income                                         | Numeric     |
| `EmploymentLength`    | Years in current employment                            | Numeric     |
| `LoanAmount`          | Requested loan amount                                  | Numeric     |
| `CreditHistory`       | Good / Average / Poor / Critical                       | Categorical |
| `HomeOwnership`       | Own / Rent / Mortgage / Other                           | Categorical |
| `ExistingDebts`       | Total existing debt amount                             | Numeric     |
| `MaritalStatus`       | Single / Married / Divorced / Widowed                   | Categorical |
| `EducationLevel`      | High School / Bachelor / Master / PhD                  | Categorical |
| `CreditRisk` (target) | **Good Credit** or **Bad Credit**                       | Categorical |

**Engineered features** (created during preprocessing):
- `Loan_Income_Ratio = LoanAmount / Income`
- `Debt_Income_Ratio = ExistingDebts / Income`

> 💡 Want to use the real German Credit Dataset from Kaggle/UCI instead? Map its columns to the schema above and save it as `data/credit_data.csv` — `train.py` will detect and use it automatically instead of generating synthetic data.

---

## ✨ Features

### 🏠 Home Page
- Project introduction & problem statement
- Technology stack overview
- Live dataset statistics (record count, class balance)

### 📊 EDA Page
- Data summary cards (rows, columns, duplicates, missing cells)
- Missing value analysis table + chart
- Class distribution chart
- Correlation heatmap
- Age, Income, and Loan Amount distribution charts
- Interactive feature explorer (choose any numeric feature & grouping category)

### 🤖 Model Performance Page
- Side-by-side comparison of **Logistic Regression**, **Decision Tree**, and **Random Forest**
- Accuracy, Precision, Recall, F1 Score, and ROC-AUC for every model
- Confusion matrices per model (tabbed view)
- Combined ROC curve comparison
- Feature importance chart for the selected best model

### 🔮 Prediction Page
- Clean input form for all applicant fields
- Real-time input validation with clear error messages
- Instant **Good Credit (Loan Approved)** / **Bad Credit (Loan Rejected)** decision
- Probability breakdown with progress bar and bar chart
- Applicant summary table with computed financial ratios

### 🎨 UI/UX
- Modern, professional custom CSS theme
- Sidebar navigation across all four pages
- Responsive multi-column layouts
- Attractive metric cards throughout
- Robust error handling (missing artifacts, invalid inputs, unseen categories)

---

## 🧠 Model Training Methodology

1. **Preprocessing**: median/mode imputation for missing values, duplicate removal, IQR-based outlier capping.
2. **Feature Engineering**: loan-to-income and debt-to-income ratios.
3. **Encoding**: Label Encoding for categorical features (stable, fixed-shape output for inference).
4. **Scaling**: StandardScaler on all numeric features.
5. **Training**: 80/20 stratified train-test split; Logistic Regression, Decision Tree, and Random Forest are trained and evaluated.
6. **Model Selection**: best model chosen by highest **F1 Score** (a balanced metric for binary classification), with full metrics for all candidates displayed in-app.
7. **Persistence**: best model, scaler, and encoders saved via Joblib for use by the Streamlit app.

---

## 📸 Screenshots

> Add screenshots of your running application here after launching it locally.

| Page | Screenshot |
|------|------------|
| Home | `outputs/charts/screenshot_home.png` |
| EDA | `outputs/charts/screenshot_eda.png` |
| Model Performance | `outputs/charts/screenshot_model_performance.png` |
| Prediction | `outputs/charts/screenshot_prediction.png` |

---

## 🔮 Future Improvements

- Integrate the real German Credit Dataset (UCI/Kaggle) directly with automated column mapping.
- Add hyperparameter tuning (GridSearchCV / Optuna) for all candidate models.
- Add SHAP-based explainability for individual predictions.
- Support batch predictions via CSV upload.
- Add user authentication and prediction history logging.
- Deploy to Streamlit Community Cloud / Docker / cloud platforms (AWS, GCP, Azure).
- Add additional models (XGBoost, LightGBM, Gradient Boosting) to the comparison.
- Add automated unit tests (pytest) for preprocessing and prediction functions.

---

## ⚠️ Disclaimer

This project uses a synthetic dataset (or a user-supplied substitute) for **educational and demonstration purposes only**. Predictions made by this application should **not** be used for real-world lending or financial decisions.

---

## 📄 License

This project is open-source and available for educational use.
