"""
train_xgb_news_2022_2025.py

Train an XGBoost classifier to predict large NVDA moves using:
    - Price features (Open, High, Low, Close, Volume)
    - Daily news sentiment features (FinBERT + VADER)
"""

import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from xgboost import XGBClassifier
import joblib

# Paths and configuration
PRICE_PATH = Path("data/processed/nvda_price_2022_2025_with_labels.csv")
NEWS_PATH = Path("data/processed/nvda_news_daily_features.csv")

OUTPUT_MERGED = Path("data/processed/news_price_2022_2025_big_moves_dataset.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "xgb_news_2022_2025.pkl"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_MERGED.parent.mkdir(parents=True, exist_ok=True)

RETURN_THRESHOLD = 0.01  # threshold for defining big moves


# Load data
print(f"Reading price data from: {PRICE_PATH}")
price_df = pd.read_csv(PRICE_PATH)

print(f"Reading news daily features from: {NEWS_PATH}")
news_df = pd.read_csv(NEWS_PATH)

print("Price rows:", len(price_df))
print("News daily rows:", len(news_df))

price_df["Date"] = pd.to_datetime(price_df["Date"])
news_df["date"] = pd.to_datetime(news_df["date"])

price_df["date"] = price_df["Date"].dt.date
news_df["date"] = news_df["date"].dt.date

# Recompute big_move_label using the specified threshold
price_df["big_move_label"] = pd.NA
price_df.loc[price_df["next_day_return"] > RETURN_THRESHOLD, "big_move_label"] = 1
price_df.loc[price_df["next_day_return"] < -RETURN_THRESHOLD, "big_move_label"] = 0

num_up = (price_df["big_move_label"] == 1).sum()
num_down = (price_df["big_move_label"] == 0).sum()
print(f"Big up days (label=1): {num_up}")
print(f"Big down days (label=0): {num_down}")

price_df = price_df.dropna(subset=["big_move_label"]).copy()
price_df["big_move_label"] = price_df["big_move_label"].astype(int)

# Merge price and news
merged = pd.merge(price_df, news_df, on="date", how="inner")

print("\nAfter merge:")
print("Merged rows:", len(merged))
print("Merged columns:", merged.columns.tolist())

if "news_count" in merged.columns:
    merged = merged[merged["news_count"] > 0].copy()
    print("Rows after filtering news_count > 0:", len(merged))

merged.to_csv(OUTPUT_MERGED, index=False)
print(f"Saved merged news+price dataset to: {OUTPUT_MERGED}")

# Select features and target
price_feature_cols = ["Open", "High", "Low", "Close", "Volume"]

news_feature_cols = [
    "news_count",
    "news_finbert_avg", "news_finbert_std", "news_finbert_max", "news_finbert_min",
    "news_vader_avg", "news_vader_std", "news_vader_max", "news_vader_min",
    "num_pos_news", "num_neg_news", "num_neu_news",
    "pos_ratio", "neg_ratio",
]

all_feature_cols = price_feature_cols + news_feature_cols

missing_cols = [c for c in all_feature_cols if c not in merged.columns]
if missing_cols:
    raise ValueError(f"Missing feature columns in merged data: {missing_cols}")

X = merged[all_feature_cols].copy()
y = merged["big_move_label"].copy()

print("\nNumber of samples:", len(X))
print("Number of features:", X.shape[1])

# Time-based train/test split
merged_sorted = merged.sort_values("date").reset_index(drop=True)
X_sorted = merged_sorted[all_feature_cols]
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
print("\nTraining XGBoost classifier (news-only, 2022–2025)...")

xgb_clf = XGBClassifier(
    n_estimators=400,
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
y_pred = xgb_clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, digits=3)

print("\n===== XGBoost Performance (news-only 2022–2025, big moves) =====")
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

print("\n===== Feature Importances (XGBoost news-only 2022–2025) =====")
print(feat_importance_df)

# Save model
joblib.dump(xgb_clf, MODEL_PATH)
print(f"\nXGBoost news model (2022–2025) saved to: {MODEL_PATH}")