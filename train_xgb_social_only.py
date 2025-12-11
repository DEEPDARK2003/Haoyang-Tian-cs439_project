"""
train_xgb_social_only.py

"""

import pandas as pd
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
from xgboost import XGBClassifier

# Configuration

PRICE_PATH = Path("data/processed/nvda_price_with_labels.csv")
TW_PATH = Path("data/processed/twitter_daily_features.csv")
RD_PATH = Path("data/processed/reddit_daily_features.csv")

OUTPUT_MERGED = Path("data/processed/social_price_big_moves_dataset.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "xgb_social_only.pkl"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_MERGED.parent.mkdir(parents=True, exist_ok=True)

RETURN_THRESHOLD = 0.001  # 1% big move

# Load data
print(f"Reading price data from: {PRICE_PATH}")
price_df = pd.read_csv(PRICE_PATH)

print(f"Reading Twitter daily features from: {TW_PATH}")
tw_df = pd.read_csv(TW_PATH)

print(f"Reading Reddit daily features from: {RD_PATH}")
rd_df = pd.read_csv(RD_PATH)

print("Price rows:", len(price_df))
print("Twitter daily rows:", len(tw_df))
print("Reddit daily rows:", len(rd_df))

# Create big_move_label from price
required_cols = ["Close", "Close_Next_Day", "Date"]
for col in required_cols:
    if col not in price_df.columns:
        raise ValueError(f"Missing required column in price data: {col}")

price_df["next_day_return"] = (price_df["Close_Next_Day"] - price_df["Close"]) / price_df["Close"]

price_df["big_move_label"] = pd.NA
price_df.loc[price_df["next_day_return"] > RETURN_THRESHOLD, "big_move_label"] = 1
price_df.loc[price_df["next_day_return"] < -RETURN_THRESHOLD, "big_move_label"] = 0

num_up = (price_df["big_move_label"] == 1).sum()
num_down = (price_df["big_move_label"] == 0).sum()
print(f"Big up days (label=1): {num_up}")
print(f"Big down days (label=0): {num_down}")

price_df = price_df.dropna(subset=["big_move_label"]).copy()
price_df["big_move_label"] = price_df["big_move_label"].astype(int)

# Convert Date to date-only
price_df["date"] = pd.to_datetime(price_df["Date"]).dt.date

# Ensure tw_df and rd_df date format
tw_df["date"] = pd.to_datetime(tw_df["date"]).dt.date
rd_df["date"] = pd.to_datetime(rd_df["date"]).dt.date

# Merge price, Twitter, Reddit
merged = pd.merge(price_df, tw_df, on="date", how="left")
merged = pd.merge(merged, rd_df, on="date", how="left")

# Fill missing social features with 0 (days without tweets/reddit)
merged = merged[(merged["rd_count"] > 0) | (merged["tw_count"] > 0)]
merged = merged.fillna(0.0)

print("\nAfter merge:")
print("Merged rows:", len(merged))
print("Merged columns:", merged.columns.tolist())

merged.to_csv(OUTPUT_MERGED, index=False)
print(f"Saved merged social+price dataset to: {OUTPUT_MERGED}")

# Select features and target
price_feature_cols = ["Open", "High", "Low", "Close", "Volume"]

tw_feature_cols = [
    "tw_count", "tw_finbert_avg", "tw_finbert_std", "tw_finbert_max", "tw_finbert_min",
    "tw_vader_avg", "tw_vader_std", "tw_vader_max", "tw_vader_min",
    "tw_num_pos", "tw_num_neg", "tw_num_neu",
    "tw_pos_ratio", "tw_neg_ratio",
]

rd_feature_cols = [
    "rd_count", "rd_finbert_avg", "rd_finbert_std", "rd_finbert_max", "rd_finbert_min",
    "rd_vader_avg", "rd_vader_std", "rd_vader_max", "rd_vader_min",
    "rd_num_pos", "rd_num_neg", "rd_num_neu",
    "rd_pos_ratio", "rd_neg_ratio",
]

all_feature_cols = price_feature_cols + tw_feature_cols + rd_feature_cols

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
print("\nTraining XGBoost classifier (social-only)...")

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

print("===== XGBoost Performance (Social-only, Big Moves) =====")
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

print("\n===== Feature Importances (XGBoost Social-only) =====")
print(feat_importance_df)


# Save model
joblib.dump(xgb_clf, MODEL_PATH)
print(f"\nXGBoost social model saved to: {MODEL_PATH}")
