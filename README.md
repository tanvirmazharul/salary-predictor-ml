# 💼 Job Market Salary Predictor — ML Project

> A machine learning project that predicts software developer salaries based on role, experience, skills, location, and company size. Built with Python, scikit-learn, and real-world feature engineering techniques.

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

This project tackles a real-world regression problem: **predicting a developer's annual salary** given their profile. It demonstrates the full ML pipeline — from synthetic data generation and feature engineering, through multi-model training and evaluation, to prediction and rich visualisations.

It is inspired by data from the Stack Overflow Developer Survey and reflects realistic salary distributions across Europe and North America.

---

## 🧠 What This Project Covers

| Concept | Implementation |
|---|---|
| Data Generation | Realistic synthetic dataset (2,000 records) with domain-informed distributions |
| Feature Engineering | Derived features: `exp_squared`, `skills_x_exp`, `tech_stack_score`, `is_senior` |
| Encoding | `LabelEncoder` for categorical variables (role, country, education) |
| Model Training | Random Forest, Gradient Boosting, Ridge Regression |
| Model Evaluation | MAE, RMSE, R², 5-fold cross-validation |
| Visualisation | 6-panel matplotlib/seaborn dashboard |
| Prediction | Function to predict salary for any custom developer profile |

---

## 📊 Results

| Model | MAE | R² | CV R² |
|---|---|---|---|
| **Gradient Boosting** ✅ | ~€3,800 | **0.877** | **0.892** |
| Random Forest | ~€5,300 | 0.759 | 0.778 |
| Ridge Regression | ~€9,600 | 0.284 | 0.420 |

> Gradient Boosting achieved the best generalisation (R² ≈ 0.88), meaning it explains ~88% of salary variance from the input features.

---

## 📈 Dashboard Preview

Running the project generates a 6-panel visual dashboard (`salary_dashboard.png`):

- **Median salary by role** (horizontal bar chart)
- **Model R² comparison** (bar chart)
- **Actual vs Predicted** scatter plot
- **Feature importance** (Random Forest)
- **Salary growth by company size** over years of experience
- **Median salary by country** (colour-coded bar chart)

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/tanvirmazharul/salary-predictor-ml.git
cd salary-predictor-ml
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the project
```bash
python salary_predictor.py
```

That's it. The console prints model metrics and sample predictions. The dashboard PNG is saved to the current folder.

---

## 🔧 Custom Prediction

You can call `predict_salary()` directly with any profile:

```python
from salary_predictor import *

df = generate_dataset(2000)
df_feat, feature_cols, le_role, le_country, le_edu, le_company = feature_engineer(df)
# ... train model (see main())

salary = predict_salary(
    model       = best_model,
    le_role     = le_role,
    le_country  = le_country,
    le_edu      = le_edu,
    le_company  = le_company,
    role        = "Full Stack Developer",
    country     = "Finland",
    education   = "Bachelor's",
    years_exp   = 3,
    num_skills  = 5,
    remote      = 1,
    team_size   = 10,
    has_ml      = 1,
    has_cloud   = 1,
    company_size = "Mid-size",
)
print(f"Predicted salary: €{salary:,.0f}")
# → Predicted salary: €76,651
```

---

## 📁 Project Structure

```
salary-predictor-ml/
├── salary_predictor.py   # Main script (data → features → models → plots → predictions)
├── requirements.txt      # Python dependencies
├── salary_dashboard.png  # Generated visual report (after running)
└── README.md             # This file
```

---

## 🛣️ Potential Extensions

- Replace synthetic data with real Stack Overflow Survey CSV
- Add a Streamlit web UI for interactive predictions
- Experiment with XGBoost / LightGBM for higher accuracy
- Add SHAP explainability plots
- Deploy as a REST API with FastAPI

---

## 🧑‍💻 Author

**Tanvir Mazharul** — Software Developer & ML Enthusiast  
📍 Lappeenranta, Finland  
🔗 [tanvirmazharul.com](https://www.tanvirmazharul.com)  
📧 tanvirmazharul04@gmail.com

---

## 📄 License

MIT License — free to use, modify, and distribute.
