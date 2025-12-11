"""
train_xgb_news_only.py

Train an XGBoost classifier to predict large NVDA moves using
daily news sentiment features and basic price features.
"""

import pandas as pd
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
from xgboost import XGBClassifier

# Configuration
PRICE_PATH = Path("data/processed/nvda_price_big_moves_labels.csv")
NEWS_PATH = Path("data/processed/nvda_news_daily_features.csv")

OUTPUT_MERGED = Path("data/processed/news_price_big_moves_dataset.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "xgb_news_only.pkl"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_MERGED.parent.mkdir(parents=True, exist_ok=True)

# Load data
print(f"Reading price data from: {PRICE_PATH}")
price_df = pd.read_csv(PRICE_PATH)

print(f"Reading news daily features from: {NEWS_PATH}")
news_df = pd.read_csv(NEWS_PATH)

print("Price columns:", price_df.columns.tolist())
print("News columns:", news_df.columns.tolist())
print("Price rows:", len(price_df))
print("News daily rows:", len(news_df))

# Prepare date columns and merge
if "Date" not in price_df.columns:
    raise ValueError("Column 'Date' not found in price_df.")

price_df["date"] = pd.to_datetime(price_df["Date"]).dt.date

if "date" not in news_df.columns:
    raise ValueError("Column 'date' not found in news_df.")

news_df["date"] = pd.to_datetime(news_df["date"]).dt.date

merged = pd.merge(price_df, news_df, on="date", how="inner")

print("\nAfter merge:")
print("Merged rows:", len(merged))
print("Merged columns:", merged.columns.tolist())

if "big_move_label" not in merged.columns:
    raise ValueError("Column 'big_move_label' not found in merged data.")

merged = merged.dropna(subset=["big_move_label"]).copy()
merged["big_move_label"] = merged["big_move_label"].astype(int)

print("Rows after dropping missing labels:", len(merged))

merged.to_csv(OUTPUT_MERGED, index=False)
print(f"Saved merged dataset to: {OUTPUT_MERGED}")

# Select features and target
price_feature_cols = ["Open", "High", "Low", "Close", "Volume"]

news_feature_cols = [
    "news_count",
    "news_finbert_avg",
    "news_finbert_std",
    "news_finbert_max",
    "news_finbert_min",
    "news_vader_avg",
    "news_vader_std",
    "news_vader_max",
    "news_vader_min",
    "num_pos_news",
    "num_neg_news",
    "num_neu_news",
    "pos_ratio",
    "neg_ratio",
]

all_feature_cols = price_feature_cols + news_feature_cols
missing_cols = [c for c in all_feature_cols if c not in merged.columns]
if missing_cols:
    raise ValueError(f"The following feature columns are missing in merged data: {missing_cols}")

X = merged[all_feature_cols].copy()
y = merged["big_move_label"].copy()
X = X.fillna(0.0)

print("\nNumber of samples:", len(X))
print("Number of features:", X.shape[1])

# Time-based train/test split
merged_sorted = merged.sort_values("date").reset_index(drop=True)

X_sorted = merged_sorted[all_feature_cols].fillna(0.0)
y_sorted = merged_sorted["big_move_label"]

n_samples = len(X_sorted)
train_size = int(n_samples * 0.8)

X_train = X_sorted.iloc[:train_size]
y_train = y_sorted.iloc[:train_size]

X_test = X_sorted.iloc[train_size:]
y_test = y_sorted.iloc[train_size:]

print("\nTime-based split:")
print(f"Train samples: {len(X_train)}")
print(f"Test samples:  {len(X_test)}")

# Train XGBoost classifier
print("\nTraining XGBoost classifier...")

xgb_clf = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)

xgb_clf.fit(X_train, y_train)
print("Training completed.")

# Evaluation
print("\nEvaluating on test set...")

y_pred = xgb_clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, digits=3)

print("===== XGBoost Performance (News-only, Big Moves) =====")
print(f"Accuracy: {acc:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:\n", report)

# Feature importance
importances = xgb_clf.feature_importances_
feat_importance_df = (
    pd.DataFrame({"feature": all_feature_cols, "importance": importances})
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)

print("\n===== Feature Importances (XGBoost) =====")
print(feat_importance_df)

# Save model
joblib.dump(xgb_clf, MODEL_PATH)
print(f"\nXGBoost model saved to: {MODEL_PATH}")
