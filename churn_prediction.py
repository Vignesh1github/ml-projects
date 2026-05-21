# ============================================================
# Customer Churn Prediction
# Author: Vigneshwaran M
# Dataset: Telco Customer Churn (Kaggle)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────
# Download dataset from:
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# Save as 'WA_Fn-UseC_-Telco-Customer-Churn.csv' in same folder

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("=" * 55)
print("CUSTOMER CHURN PREDICTION — VIGNESHWARAN M")
print("=" * 55)
print(f"\nDataset shape: {df.shape}")
print(f"Churn rate   : {df['Churn'].value_counts(normalize=True)['Yes']*100:.1f}%\n")

# ─────────────────────────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────────────────────────
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.dropna(inplace=True)
df.drop(columns=["customerID"], inplace=True)

# ─────────────────────────────────────────────────────────────
# 3. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("Customer Churn — EDA", fontsize=15, fontweight="bold")

# (a) Churn distribution
churn_counts = df["Churn"].value_counts()
axes[0, 0].bar(churn_counts.index, churn_counts.values, color=["#4CAF50", "#F44336"])
axes[0, 0].set_title("Churn Distribution")
axes[0, 0].set_ylabel("Count")
for i, v in enumerate(churn_counts.values):
    axes[0, 0].text(i, v + 50, str(v), ha="center", fontweight="bold")

# (b) Contract type vs churn
contract_churn = df.groupby("Contract")["Churn"].apply(
    lambda x: (x == "Yes").sum() / len(x) * 100
)
axes[0, 1].bar(contract_churn.index, contract_churn.values, color=["#FF7043", "#42A5F5", "#66BB6A"])
axes[0, 1].set_title("Churn Rate by Contract Type (%)")
axes[0, 1].set_ylabel("Churn %")
for i, v in enumerate(contract_churn.values):
    axes[0, 1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontweight="bold")

# (c) Tenure distribution by churn
churned = df[df["Churn"] == "Yes"]["tenure"]
not_churned = df[df["Churn"] == "No"]["tenure"]
axes[1, 0].hist(not_churned, bins=30, alpha=0.6, label="No Churn", color="#42A5F5")
axes[1, 0].hist(churned, bins=30, alpha=0.6, label="Churned", color="#F44336")
axes[1, 0].set_title("Tenure Distribution by Churn")
axes[1, 0].set_xlabel("Tenure (months)")
axes[1, 0].legend()

# (d) Monthly charges vs churn
axes[1, 1].boxplot(
    [df[df["Churn"] == "No"]["MonthlyCharges"],
     df[df["Churn"] == "Yes"]["MonthlyCharges"]],
    labels=["No Churn", "Churned"]
)
axes[1, 1].set_title("Monthly Charges vs Churn")
axes[1, 1].set_ylabel("Monthly Charges ($)")

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=150, bbox_inches="tight")
print("✅ EDA plots saved → eda_plots.png")
plt.show()

# Key insight
month_to_month_churn = df[df["Contract"] == "Month-to-month"]["Churn"].value_counts(normalize=True)["Yes"] * 100
two_year_churn = df[df["Contract"] == "Two year"]["Churn"].value_counts(normalize=True)["Yes"] * 100
print(f"\n📊 KEY INSIGHT: Month-to-month customers churn at {month_to_month_churn:.1f}% "
      f"vs only {two_year_churn:.1f}% for 2-year contracts "
      f"({month_to_month_churn/two_year_churn:.1f}x higher risk)\n")

# ─────────────────────────────────────────────────────────────
# 4. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────
le = LabelEncoder()
cat_cols = df.select_dtypes(include="object").columns.tolist()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ─────────────────────────────────────────────────────────────
# 5. MODEL TRAINING
# ─────────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

print("─" * 45)
print(f"{'Model':<25} {'Accuracy':>10} {'ROC-AUC':>10}")
print("─" * 45)

best_model = None
best_auc = 0

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, proba)
    print(f"{name:<25} {acc*100:>9.1f}% {auc:>10.3f}")

    if auc > best_auc:
        best_auc = auc
        best_model = (name, model, preds, proba)

print("─" * 45)
print(f"\n🏆 Best model: {best_model[0]} (ROC-AUC: {best_auc:.3f})\n")

# ─────────────────────────────────────────────────────────────
# 6. BEST MODEL — DETAILED RESULTS
# ─────────────────────────────────────────────────────────────
name, model, preds, proba = best_model
print(f"Classification Report — {name}")
print(classification_report(y_test, preds, target_names=["No Churn", "Churned"]))

# Confusion matrix + ROC curve plot
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle(f"Model Results — {name}", fontsize=13, fontweight="bold")

cm = confusion_matrix(y_test, preds)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
            xticklabels=["No Churn", "Churned"],
            yticklabels=["No Churn", "Churned"])
axes[0].set_title("Confusion Matrix")
axes[0].set_ylabel("Actual")
axes[0].set_xlabel("Predicted")

fpr, tpr, _ = roc_curve(y_test, proba)
axes[1].plot(fpr, tpr, color="#4CAF50", lw=2, label=f"ROC (AUC = {best_auc:.3f})")
axes[1].plot([0, 1], [0, 1], "k--", lw=1)
axes[1].set_title("ROC Curve")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.savefig("model_results.png", dpi=150, bbox_inches="tight")
print("✅ Model results saved → model_results.png")
plt.show()

# ─────────────────────────────────────────────────────────────
# 7. FEATURE IMPORTANCE (Random Forest)
# ─────────────────────────────────────────────────────────────
if hasattr(model, "feature_importances_"):
    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False).head(10)

    plt.figure(figsize=(9, 5))
    plt.barh(importance_df["Feature"][::-1], importance_df["Importance"][::-1], color="#42A5F5")
    plt.title("Top 10 Features Driving Churn", fontweight="bold")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
    print("✅ Feature importance saved → feature_importance.png\n")
    print("Top 5 churn drivers:")
    for _, row in importance_df.head(5).iterrows():
        print(f"  • {row['Feature']:<22} {row['Importance']:.4f}")
    plt.show()

print("\n✅ All done! Outputs: eda_plots.png, model_results.png, feature_importance.png")
