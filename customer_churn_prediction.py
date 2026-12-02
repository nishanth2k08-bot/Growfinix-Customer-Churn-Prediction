"""
Task 3: E-Commerce - Customer Churn Prediction
Growfinix Machine Learning Internship (2026)

Tech Stack: Python, Pandas, Scikit-Learn (Random Forest), XGBoost
Focus: Predicting app deletion / subscription cancellation from activity, purchase history,
       and engagement metrics with leakage-free preprocessing and slice-based analysis.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_or_create_dataset(csv_path: Path) -> pd.DataFrame:
    """Load or generate a realistic E-Commerce Customer Churn dataset (5,630 customers)."""
    if csv_path.exists():
        return pd.read_csv(csv_path)

    rng = np.random.default_rng(42)
    n = 5630

    tenure = np.clip(rng.exponential(scale=10.5, size=n), 0, 61).round(0)
    preferred_login = rng.choice(["Mobile Phone", "Phone", "Computer"], size=n, p=[0.49, 0.22, 0.29])
    city_tier = rng.choice([1, 2, 3], size=n, p=[0.65, 0.05, 0.30])
    warehouse_to_home = np.clip(rng.normal(15.6, 8.2, size=n), 5, 45).round(0)
    preferred_payment = rng.choice(
        ["Debit Card", "UPI", "Credit Card", "Cash on Delivery", "E wallet"],
        size=n,
        p=[0.41, 0.14, 0.27, 0.09, 0.09],
    )
    hour_spend_on_app = np.clip(rng.normal(2.93, 0.72, size=n), 0, 5).round(1)
    num_devices = rng.choice([1, 2, 3, 4, 5, 6], size=n, p=[0.05, 0.06, 0.30, 0.42, 0.14, 0.03])
    satisfaction_score = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.20, 0.11, 0.30, 0.19, 0.20])
    complain = rng.binomial(1, 0.285, size=n)
    order_amount_hike = np.clip(rng.normal(15.7, 3.6, size=n), 11, 26).round(0)
    coupon_used = np.clip(rng.poisson(1.75, size=n), 0, 12)
    order_count = np.clip(rng.poisson(3.0, size=n) + 1, 1, 16)
    days_since_last_order = np.clip(rng.exponential(4.5, size=n), 0, 31).round(0)
    cashback_amount = np.clip(120 + 18 * order_count + rng.normal(0, 35, size=n), 20, 330).round(2)

    # Inject realistic missing values (~3-4% in select columns)
    tenure_with_na = tenure.astype(float)
    tenure_with_na[rng.random(n) < 0.04] = np.nan
    days_with_na = days_since_last_order.astype(float)
    days_with_na[rng.random(n) < 0.03] = np.nan

    logit = (
        -1.60
        - 0.14 * tenure
        + 1.35 * complain
        + 1.25 * ((complain == 1) & (tenure <= 4)).astype(float)
        + 0.08 * days_since_last_order
        + 0.95 * ((days_since_last_order >= 8) & (cashback_amount < 175)).astype(float)
        + 0.035 * warehouse_to_home
        - 0.25 * hour_spend_on_app
        + 1.15 * (satisfaction_score <= 2).astype(float)
        - 0.009 * (cashback_amount - 170)
        + 0.55 * (preferred_payment == "Cash on Delivery").astype(float)
        + 0.30 * (city_tier == 3).astype(float)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = rng.binomial(1, prob)

    df = pd.DataFrame(
        {
            "CustomerID": np.arange(50001, 50001 + n),
            "Tenure": tenure_with_na,
            "PreferredLoginDevice": preferred_login,
            "CityTier": city_tier,
            "WarehouseToHome": warehouse_to_home,
            "PreferredPaymentMode": preferred_payment,
            "HourSpendOnApp": hour_spend_on_app,
            "NumberOfDeviceRegistered": num_devices,
            "SatisfactionScore": satisfaction_score,
            "Complain": complain,
            "OrderAmountHikeFromlastYear": order_amount_hike,
            "CouponUsed": coupon_used,
            "OrderCount": order_count,
            "DaySinceLastOrder": days_with_na,
            "CashbackAmount": cashback_amount,
            "Churn": churn,
        }
    )
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Generated E-Commerce Customer Churn dataset ({len(df):,} rows).")
    return df


def evaluate(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluate classification model on held-out test set."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def main() -> None:
    print("=" * 68)
    print("TASK 3: E-COMMERCE CUSTOMER CHURN PREDICTION (RANDOM FOREST & XGBOOST)")
    print("=" * 68)

    df = load_or_create_dataset(DATA_DIR / "ecommerce_churn.csv")
    churn_rate = float(df["Churn"].mean() * 100)
    print(f"Customers: {len(df):,} | Churn Rate: {churn_rate:.2f}%")
    print(f"Missing values:\n{df.isna().sum()[df.isna().sum() > 0]}")

    # EDA Plot
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    churn_counts = df["Churn"].value_counts().sort_index()
    sns.barplot(
        x=["Retained (0)", "Churned (1)"],
        y=churn_counts.values,
        hue=["Retained (0)", "Churned (1)"],
        legend=False,
        palette=["#2A9D8F", "#E76F51"],
        ax=axes[0],
    )
    axes[0].set_title(f"Customer Churn Split ({churn_rate:.1f}% Churn)", fontweight="bold")

    sns.boxplot(
        data=df, x="Churn", y="Tenure", hue="Churn", legend=False,
        palette={0: "#2A9D8F", 1: "#E76F51"}, ax=axes[1]
    )
    axes[1].set_title("Tenure (Months) vs. Churn", fontweight="bold")

    complain_churn = df.groupby("Complain")["Churn"].mean() * 100
    sns.barplot(
        x=["No Complaint (0)", "Filed Complaint (1)"],
        y=complain_churn.values,
        hue=["No Complaint (0)", "Filed Complaint (1)"],
        legend=False,
        palette=["#264653", "#E63946"],
        ax=axes[2],
    )
    axes[2].set_title("Churn Rate (%) by Complaint Status", fontweight="bold")
    axes[2].set_ylabel("Churn Rate (%)")

    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / "01_churn_eda.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Drop ID column before modeling
    X = df.drop(columns=["CustomerID", "Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cat_cols = ["PreferredLoginDevice", "PreferredPaymentMode"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    scale_pos = float((y_train == 0).sum() / (y_train == 1).sum())

    models = {
        "Dummy Baseline": Pipeline([("prep", preprocessor), ("clf", DummyClassifier(strategy="most_frequent"))]),
        "Logistic Regression": Pipeline(
            [("prep", preprocessor), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", preprocessor),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=250, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("prep", preprocessor),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=5,
                        learning_rate=0.06,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        scale_pos_weight=scale_pos,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        res = evaluate(name, pipe, X_test, y_test)
        if name != "Dummy Baseline":
            cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
            res["cv_roc_auc_mean"] = round(float(cv_auc.mean()), 4)
        else:
            res["cv_roc_auc_mean"] = 0.5
        results.append(res)

    metrics_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k not in ("y_pred", "y_prob")} for r in results]
    )
    print("\nModel Comparison (5-Fold CV & Held-Out Test):")
    print(metrics_df.to_string(index=False))

    # Plot Confusion Matrices & ROC Curves
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, res in zip(axes[:2], results[2:]):
        cm = confusion_matrix(y_test, res["y_pred"])
        ConfusionMatrixDisplay(cm, display_labels=["Retained", "Churned"]).plot(
            ax=ax, cmap="Oranges", colorbar=False
        )
        ax.set_title(f"{res['model']}\nF1={res['f1_score']:.3f} | AUC={res['roc_auc']:.3f}", fontweight="bold")

    for res in results:
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        axes[2].plot(fpr, tpr, lw=2, label=f"{res['model']} (AUC={res['roc_auc']:.3f})")
    axes[2].plot([0, 1], [0, 1], "k--", alpha=0.6)
    axes[2].set_title("ROC Curve Comparison", fontweight="bold")
    axes[2].set_xlabel("False Positive Rate")
    axes[2].set_ylabel("True Positive Rate")
    axes[2].legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / "02_model_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Feature Importance (XGBoost)
    xgb_pipe = models["XGBoost"]
    feat_names = xgb_pipe.named_steps["prep"].get_feature_names_out()
    importances = xgb_pipe.named_steps["clf"].feature_importances_
    imp_df = (
        pd.DataFrame({"feature": feat_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(12)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=imp_df, x="importance", y="feature", hue="feature", legend=False, palette="viridis", ax=ax)
    ax.set_title("Top 12 Churn Drivers (XGBoost Feature Importance)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(SCREENSHOTS_DIR / "03_xgboost_feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    best_model = max(results[1:], key=lambda r: r["roc_auc"])
    summary = {
        "task": "Task 3: E-Commerce - Customer Churn Prediction",
        "total_customers": int(len(df)),
        "churn_rate_pct": round(churn_rate, 2),
        "metrics": [{k: v for k, v in r.items() if k not in ("y_pred", "y_prob")} for r in results],
        "recommended_model": best_model["model"],
    }
    (BASE_DIR / "outputs_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[SUCCESS] Task 3 complete. Screenshots and summary saved.")


if __name__ == "__main__":
    main()
