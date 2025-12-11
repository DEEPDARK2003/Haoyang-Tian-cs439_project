"""
train_xgb_regression.py

"""

import pandas as pd
from pathlib import Path

from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score
from xgboost import XGBRegressor
import joblib

# Load merged dataset
INPUT_PATH = Path("data/processed/social_price_big_moves_dataset.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "xgb_social_regressor.pkl"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print(f"Reading merged dataset from: {INPUT_PATH}")
df = pd.read_csv(INPUT_PATH)

print("Rows:", len(df))
print("Columns:", df.columns.tolist())

# Prepare features and target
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

all_features = price_feature_cols + tw_feature_cols + rd_feature_cols

missing = [c for c in all_features if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

X = df[all_features].copy()

if "next_day_return" not in df.columns:
    raise ValueError("next_day_return not found!")

y = df["next_day_return"].copy()

# Time-based split
df_sorted = df.sort_values("date").reset_index(drop=True)
X = df_sorted[all_features]
y = df_sorted["next_day_return"]

train_size = int(len(X) * 0.8)

X_train = X.iloc[:train_size]
y_train = y.iloc[:train_size]

X_test = X.iloc[train_size:]
y_test = y.iloc[train_size:]

print("\nTime split:")
print(f"Train: {len(X_train)} rows")
print(f"Test:  {len(X_test)} rows")

# Train XGBRegressor
print("\nTraining XGBRegressor...")

model = XGBRegressor(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)
print("Training completed.")

# Evaluate
preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)
rmse = root_mean_squared_error(y_test, preds)
r2 = r2_score(y_test, preds)

print("\n===== Regression Performance =====")
print(f"MAE:  {mae:.6f}")
print(f"RMSE: {rmse:.6f}")
print(f"R^2:  {r2:.6f}")
direction_acc = ( (preds > 0) == (y_test > 0) ).mean()
print(f"\nDirectional Accuracy (pred>0 means UP): {direction_acc:.4f}")

# Feature importance

importances = model.feature_importances_

fi = (
    pd.DataFrame({"feature": all_features, "importance": importances})
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)

print("\n===== Feature Importances =====")
print(fi.head(20))
# Save model

joblib.dump(model, MODEL_PATH)
print(f"\nModel saved to: {MODEL_PATH}")
