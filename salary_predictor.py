"""
============================================================
  Job Market Salary Predictor
  Author: Tanvir Mazharul
  GitHub: github.com/tanvirmazharul
  
  A machine learning project that predicts software developer
  salaries based on experience, skills, location, and role.
  Uses ensemble ML with feature engineering + visual analysis.
============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance


# ─────────────────────────────────────────────
#  1. SYNTHETIC DATASET GENERATION
#  (Mimics real-world Stack Overflow survey data)
# ─────────────────────────────────────────────

np.random.seed(42)
N = 2000

ROLES = ["Frontend Developer", "Backend Developer", "Full Stack Developer",
         "Data Scientist", "ML Engineer", "DevOps Engineer", "QA Engineer"]

COUNTRIES = ["Finland", "Germany", "Netherlands", "Sweden", "USA",
             "UK", "Estonia", "Denmark", "Norway", "Remote"]

EDUCATION = ["High School", "Bachelor's", "Master's", "PhD", "Bootcamp"]

# Base salary maps (EUR-equivalent)
ROLE_BASE = {
    "Frontend Developer":    45000,
    "Backend Developer":     50000,
    "Full Stack Developer":  52000,
    "Data Scientist":        58000,
    "ML Engineer":           62000,
    "DevOps Engineer":       55000,
    "QA Engineer":           40000,
}

COUNTRY_MULT = {
    "Finland": 1.05, "Germany": 1.10, "Netherlands": 1.15,
    "Sweden": 1.08, "USA": 1.45, "UK": 1.20,
    "Estonia": 0.80, "Denmark": 1.18, "Norway": 1.25, "Remote": 1.00,
}

EDU_BONUS = {
    "High School": 0,
    "Bootcamp": 2000,
    "Bachelor's": 5000,
    "Master's": 9000,
    "PhD": 12000,
}

SKILLS = ["Python", "JavaScript", "React", "AWS", "Docker",
          "SQL", "TypeScript", "Git", "Machine Learning", "Linux"]

def generate_dataset(n):
    roles       = np.random.choice(ROLES, n)
    countries   = np.random.choice(COUNTRIES, n)
    education   = np.random.choice(EDUCATION, n, p=[0.05, 0.45, 0.30, 0.05, 0.15])
    experience  = np.round(np.random.exponential(4, n).clip(0, 25), 1)
    num_skills  = np.random.randint(2, 9, n)
    remote_work = np.random.choice([0, 1], n, p=[0.4, 0.6])
    team_size   = np.random.randint(2, 50, n)
    company_size = np.random.choice(["Startup", "Mid-size", "Enterprise"], n,
                                    p=[0.30, 0.40, 0.30])
    has_ml_skill = np.random.choice([0, 1], n, p=[0.55, 0.45])
    has_cloud    = np.random.choice([0, 1], n, p=[0.50, 0.50])

    salary = np.array([
        ROLE_BASE[r] * COUNTRY_MULT[c]
        + EDU_BONUS[e]
        + exp * 1800
        + ns * 600
        + rm * 1500
        + ml * 4000
        + cl * 2500
        + (3000 if sz == "Enterprise" else 1000 if sz == "Mid-size" else 0)
        + np.random.normal(0, 4000)
        for r, c, e, exp, ns, rm, ml, cl, sz
        in zip(roles, countries, education, experience,
               num_skills, remote_work, has_ml_skill, has_cloud, company_size)
    ]).clip(20000, 200000)

    df = pd.DataFrame({
        "role": roles,
        "country": countries,
        "education": education,
        "years_experience": experience,
        "num_skills": num_skills,
        "remote_work": remote_work,
        "team_size": team_size,
        "company_size": company_size,
        "has_ml_skill": has_ml_skill,
        "has_cloud_skill": has_cloud,
        "salary_eur": salary.round(-2),
    })
    return df


# ─────────────────────────────────────────────
#  2. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def feature_engineer(df):
    df = df.copy()

    # Encode categoricals
    le_role    = LabelEncoder()
    le_country = LabelEncoder()
    le_edu     = LabelEncoder()
    le_company = LabelEncoder()

    df["role_enc"]    = le_role.fit_transform(df["role"])
    df["country_enc"] = le_country.fit_transform(df["country"])
    df["edu_enc"]     = le_edu.fit_transform(df["education"])
    df["company_enc"] = le_company.fit_transform(df["company_size"])

    # Derived features
    df["exp_squared"]       = df["years_experience"] ** 2
    df["skills_x_exp"]     = df["num_skills"] * df["years_experience"]
    df["is_senior"]        = (df["years_experience"] >= 5).astype(int)
    df["tech_stack_score"] = df["has_ml_skill"] + df["has_cloud_skill"] + (df["num_skills"] / 8)

    feature_cols = [
        "role_enc", "country_enc", "edu_enc", "company_enc",
        "years_experience", "exp_squared", "num_skills",
        "remote_work", "team_size", "has_ml_skill", "has_cloud_skill",
        "skills_x_exp", "is_senior", "tech_stack_score",
    ]
    return df, feature_cols, le_role, le_country, le_edu, le_company


# ─────────────────────────────────────────────
#  3. MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────

def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Random Forest":       RandomForestRegressor(n_estimators=200, max_depth=12,
                                                      min_samples_leaf=5, random_state=42),
        "Gradient Boosting":   GradientBoostingRegressor(n_estimators=200, learning_rate=0.08,
                                                          max_depth=5, random_state=42),
        "Ridge Regression":    Ridge(alpha=10.0),
    }

    results = {}
    trained = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae  = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2   = r2_score(y_test, preds)
        cv   = cross_val_score(model, X_train, y_train, cv=5,
                               scoring="r2", n_jobs=-1).mean()
        results[name] = {"MAE": mae, "RMSE": rmse, "R²": r2, "CV R²": cv, "preds": preds}
        trained[name] = model
        print(f"  {name:22s}  MAE: €{mae:,.0f}  |  R²: {r2:.3f}  |  CV R²: {cv:.3f}")

    return results, trained


# ─────────────────────────────────────────────
#  4. SALARY PREDICTION FUNCTION
# ─────────────────────────────────────────────

def predict_salary(model, le_role, le_country, le_edu, le_company,
                   role, country, education, years_exp,
                   num_skills, remote, team_size, has_ml, has_cloud, company_size):

    role_enc    = le_role.transform([role])[0]
    country_enc = le_country.transform([country])[0]
    edu_enc     = le_edu.transform([education])[0]
    company_enc = le_company.transform([company_size])[0]
    is_senior   = int(years_exp >= 5)
    exp_sq      = years_exp ** 2
    skills_exp  = num_skills * years_exp
    tech_score  = has_ml + has_cloud + (num_skills / 8)

    X = np.array([[role_enc, country_enc, edu_enc, company_enc,
                   years_exp, exp_sq, num_skills, remote, team_size,
                   has_ml, has_cloud, skills_exp, is_senior, tech_score]])
    return model.predict(X)[0]


# ─────────────────────────────────────────────
#  5. VISUALISATIONS  (5-panel dashboard)
# ─────────────────────────────────────────────

def create_dashboard(df, results, best_model, feature_cols, X_test, y_test):
    sns.set_theme(style="whitegrid", palette="muted")
    BLUE  = "#185FA5"
    TEAL  = "#1D9E75"
    CORAL = "#D85A30"
    AMBER = "#BA7517"
    GRAY  = "#888780"

    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor("#F8F8F6")
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── Panel 1: Salary Distribution by Role
    ax1 = fig.add_subplot(gs[0, :2])
    role_order = df.groupby("role")["salary_eur"].median().sort_values().index
    colors = sns.color_palette("Blues_d", len(role_order))
    df_plot = df.copy()
    for i, role in enumerate(role_order):
        subset = df_plot[df_plot["role"] == role]["salary_eur"]
        ax1.barh(role, subset.median(), color=colors[i], alpha=0.85, edgecolor="white")
        ax1.text(subset.median() + 800, i, f"€{subset.median():,.0f}", va="center",
                 fontsize=9, color="#333")
    ax1.set_xlabel("Median Salary (EUR)", fontsize=10)
    ax1.set_title("Median Salary by Role", fontsize=13, fontweight="bold", color="#222")
    ax1.tick_params(labelsize=9)

    # ── Panel 2: Model Comparison
    ax2 = fig.add_subplot(gs[0, 2])
    model_names = list(results.keys())
    r2_scores   = [results[m]["R²"] for m in model_names]
    bar_colors  = [BLUE, TEAL, AMBER]
    bars = ax2.bar(["RF", "GB", "Ridge"], r2_scores, color=bar_colors, width=0.5,
                   edgecolor="white", linewidth=1.2)
    for bar, score in zip(bars, r2_scores):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{score:.3f}", ha="center", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("R² Score", fontsize=10)
    ax2.set_title("Model R² Comparison", fontsize=13, fontweight="bold", color="#222")
    ax2.tick_params(labelsize=9)

    # ── Panel 3: Actual vs Predicted (best model)
    ax3 = fig.add_subplot(gs[1, :2])
    best_name = max(results, key=lambda m: results[m]["R²"])
    preds     = results[best_name]["preds"]
    ax3.scatter(y_test, preds, alpha=0.35, color=TEAL, s=18, edgecolors="none")
    lims = [min(y_test.min(), preds.min()) - 2000,
            max(y_test.max(), preds.max()) + 2000]
    ax3.plot(lims, lims, "--", color=CORAL, linewidth=1.5, label="Perfect prediction")
    ax3.set_xlabel("Actual Salary (EUR)", fontsize=10)
    ax3.set_ylabel("Predicted Salary (EUR)", fontsize=10)
    ax3.set_title(f"Actual vs Predicted — {best_name}", fontsize=13,
                  fontweight="bold", color="#222")
    ax3.legend(fontsize=9)
    ax3.tick_params(labelsize=9)

    # ── Panel 4: Feature Importance
    ax4 = fig.add_subplot(gs[1, 2])
    rf_model = best_model
    importances = rf_model.feature_importances_
    feat_df = pd.DataFrame({"feature": feature_cols, "importance": importances})
    feat_df = feat_df.sort_values("importance", ascending=True).tail(8)
    colors_fi = sns.color_palette("Blues", len(feat_df))
    ax4.barh(feat_df["feature"], feat_df["importance"], color=colors_fi, edgecolor="white")
    ax4.set_title("Feature Importance (RF)", fontsize=13, fontweight="bold", color="#222")
    ax4.set_xlabel("Importance", fontsize=10)
    ax4.tick_params(labelsize=8)

    # ── Panel 5: Salary vs Experience by company size
    ax5 = fig.add_subplot(gs[2, :2])
    for size, color in zip(["Startup", "Mid-size", "Enterprise"], [CORAL, AMBER, BLUE]):
        subset = df[df["company_size"] == size].sort_values("years_experience")
        binned = subset.groupby(pd.cut(subset["years_experience"],
                                       bins=np.arange(0, 26, 2)))["salary_eur"].mean()
        ax5.plot([b.mid for b in binned.index], binned.values,
                 marker="o", markersize=5, label=size, color=color, linewidth=2)
    ax5.set_xlabel("Years of Experience", fontsize=10)
    ax5.set_ylabel("Average Salary (EUR)", fontsize=10)
    ax5.set_title("Salary Growth by Company Size", fontsize=13, fontweight="bold", color="#222")
    ax5.legend(fontsize=9)
    ax5.tick_params(labelsize=9)

    # ── Panel 6: Country salary heatmap-style bar
    ax6 = fig.add_subplot(gs[2, 2])
    country_med = df.groupby("country")["salary_eur"].median().sort_values(ascending=True)
    norm = (country_med - country_med.min()) / (country_med.max() - country_med.min())
    bar_cols = [plt.cm.Blues(0.3 + 0.6 * v) for v in norm]
    ax6.barh(country_med.index, country_med.values, color=bar_cols, edgecolor="white")
    ax6.set_title("Median Salary by Country", fontsize=13, fontweight="bold", color="#222")
    ax6.set_xlabel("Median Salary (EUR)", fontsize=10)
    ax6.tick_params(labelsize=8)

    fig.suptitle("Job Market Salary Predictor — ML Dashboard",
                 fontsize=16, fontweight="bold", color="#111", y=1.01)

    plt.savefig("salary_dashboard.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print("\n  Dashboard saved → salary_dashboard.png")
    plt.close()


# ─────────────────────────────────────────────
#  6. MAIN RUNNER
# ─────────────────────────────────────────────

def main():
    print("=" * 58)
    print("  JOB MARKET SALARY PREDICTOR  |  ML Project")
    print("  Author: Tanvir Mazharul")
    print("=" * 58)

    # Generate data
    print("\n[1/5] Generating dataset...")
    df = generate_dataset(N)
    print(f"  Dataset: {len(df):,} records, {df.shape[1]} features")
    print(f"  Salary range: €{df['salary_eur'].min():,.0f} – €{df['salary_eur'].max():,.0f}")
    print(f"  Median salary: €{df['salary_eur'].median():,.0f}")

    # Feature engineering
    print("\n[2/5] Engineering features...")
    df_feat, feature_cols, le_role, le_country, le_edu, le_company = feature_engineer(df)
    X = df_feat[feature_cols].values
    y = df_feat["salary_eur"].values
    print(f"  Feature matrix: {X.shape}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # Train models
    print("\n[3/5] Training & evaluating models...")
    results, trained_models = train_models(X_train, X_test, y_train, y_test)

    # Best model
    best_name  = max(results, key=lambda m: results[m]["R²"])
    best_model = trained_models[best_name]
    print(f"\n  Best model: {best_name}  (R² = {results[best_name]['R²']:.3f})")

    # Visualise
    print("\n[4/5] Generating dashboard...")
    create_dashboard(df, results, best_model, feature_cols, X_test, y_test)

    # Live predictions
    print("\n[5/5] Sample predictions:")
    print("-" * 58)
    test_cases = [
        ("Full Stack Developer", "Finland",     "Bachelor's", 3,  5, 1, 10, 1, 1, "Mid-size"),
        ("ML Engineer",          "Germany",     "Master's",   6,  7, 1, 20, 1, 1, "Enterprise"),
        ("QA Engineer",          "Estonia",     "Bachelor's", 1,  3, 0, 8,  0, 0, "Startup"),
        ("Data Scientist",       "Netherlands", "PhD",        8,  8, 0, 30, 1, 1, "Enterprise"),
        ("Frontend Developer",   "Remote",      "Bootcamp",   2,  4, 1, 5,  0, 0, "Startup"),
    ]
    for tc in test_cases:
        pred = predict_salary(best_model, le_role, le_country, le_edu, le_company, *tc)
        print(f"  {tc[0]:25s} | {tc[1]:12s} | {tc[2]:10s} | "
              f"{tc[3]:2.0f} yrs → Predicted: €{pred:,.0f}")

    print("\n" + "=" * 58)
    print("  Done! Check salary_dashboard.png for the visual report.")
    print("=" * 58)


if __name__ == "__main__":
    main()
