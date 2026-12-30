import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# ---------- Load ----------
df = pd.read_csv("telco_churn.csv")
print("Raw shape:", df.shape)
print("Raw columns:", df.columns.tolist())

# ---------- Normalize column names (remove spaces so all downstream code is consistent) ----------
df.columns = df.columns.str.replace(" ", "")

# ---------- Drop identifiers, geography, and leakage-risk columns ----------
columns_to_drop = [
    "CustomerID", "Count", "Country", "State", "City", "ZipCode",
    "LatLong", "Latitude", "Longitude",      
    "ChurnScore", "CLTV", "ChurnReason",      
    "ChurnLabel",                             
]
df = df.drop(columns=[c for c in columns_to_drop if c in df.columns])
print("Shape after dropping:", df.shape)

# ---------- Target ----------
df = df.rename(columns={"ChurnValue": "Churn", "TenureMonths": "tenure"})
churn_rate = df["Churn"].mean()
print(f"Churn rate: {churn_rate:.2%}")

# ---------- Clean numeric fields ----------
# TotalCharges has some blank strings for tenure=0 customers -> coerce to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
missing_total_charges = df["TotalCharges"].isna().sum()
print("Missing TotalCharges (coerced):", missing_total_charges)
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

print("\nFinal columns used for modeling:")
print(df.columns.tolist())

# ---------- Feature engineering ----------
cat_cols = df.select_dtypes(include="object").columns.tolist()
num_cols = [c for c in df.columns if c not in cat_cols + ["Churn"]]

le_dict = {}
df_enc = df.copy()
for c in cat_cols:
    le = LabelEncoder()
    df_enc[c] = le.fit_transform(df_enc[c])
    le_dict[c] = le

X = df_enc.drop(columns=["Churn"])
y = df_enc["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------- Baseline (majority class) ----------
baseline_acc = max(y_test.mean(), 1 - y_test.mean())
print(f"\nBaseline (majority-class) accuracy: {baseline_acc:.4f}")

# ---------- Models ----------
results = {}

log_reg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
log_reg.fit(X_train_scaled, y_train)
pred = log_reg.predict(X_test_scaled)
proba = log_reg.predict_proba(X_test_scaled)[:, 1]
results["Logistic Regression"] = {
    "accuracy": accuracy_score(y_test, pred),
    "precision": precision_score(y_test, pred),
    "recall": recall_score(y_test, pred),
    "f1": f1_score(y_test, pred),
    "roc_auc": roc_auc_score(y_test, proba),
}

dt = DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42)
dt.fit(X_train, y_train)
pred = dt.predict(X_test)
proba = dt.predict_proba(X_test)[:, 1]
results["Decision Tree"] = {
    "accuracy": accuracy_score(y_test, pred),
    "precision": precision_score(y_test, pred),
    "recall": recall_score(y_test, pred),
    "f1": f1_score(y_test, pred),
    "roc_auc": roc_auc_score(y_test, proba),
}

rf = RandomForestClassifier(n_estimators=300, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
pred = rf.predict(X_test)
proba = rf.predict_proba(X_test)[:, 1]
results["Random Forest"] = {
    "accuracy": accuracy_score(y_test, pred),
    "precision": precision_score(y_test, pred),
    "recall": recall_score(y_test, pred),
    "f1": f1_score(y_test, pred),
    "roc_auc": roc_auc_score(y_test, proba),
}

print("\n=== Model comparison (test set) ===")
res_df = pd.DataFrame(results).T
res_df = res_df.round(4)
print(res_df)

best_model_name = res_df["f1"].idxmax()
print(f"\nBest model by F1: {best_model_name}")
improvement_over_baseline = (res_df.loc[best_model_name, "accuracy"] - baseline_acc) * 100
print(f"Best model accuracy improvement over baseline: {improvement_over_baseline:.2f} points")

# ---------- Feature importance (Random Forest) ----------
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 8 churn drivers (Random Forest feature importance):")
print(importances.head(8))

res_df.to_csv("model_results.csv")
importances.head(10).to_csv("feature_importance.csv")
print("\nSaved model_results.csv and feature_importance.csv")

# ---------- Serialize best model + preprocessing for the API ----------
import joblib

# Serve whichever model actually won on F1 — keeps the API honest with the comparison table
best_model = {"Logistic Regression": log_reg, "Decision Tree": dt, "Random Forest": rf}[best_model_name]
joblib.dump(best_model, "churn_model.joblib")
joblib.dump(scaler, "scaler.joblib")  # only used if best model is Logistic Regression
joblib.dump(best_model_name, "best_model_name.joblib")
joblib.dump(le_dict, "label_encoders.joblib")
joblib.dump(list(X.columns), "feature_columns.joblib")
print("Saved churn_model.joblib, scaler.joblib, label_encoders.joblib, feature_columns.joblib")