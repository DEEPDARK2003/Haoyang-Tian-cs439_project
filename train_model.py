# ===========================================
# train_model.py
# Logistic Regression training script
# ===========================================

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# Load final dataset
data_path = Path("data/processed/final_dataset.csv")
df = pd.read_csv(data_path)

print("Head of dataset:")
print(df.head())

# Features and label
feature_cols = [
    "Open", "High", "Low", "Close", "Volume",
    "tw_avg_sent", "tw_vol", "tw_posts",
    "rd_avg_sent", "rd_vol", "rd_posts"
]

X = df[feature_cols]
y = df["Price_Up"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

print("\nTrain size:", len(X_train))
print("Test size:", len(X_test))

# Standardization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Logistic Regression
model = LogisticRegression(max_iter=500)
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)

# Evaluation
print("\n===== Model Performance =====")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Feature coefficients
coef = model.coef_[0]
feature_importance = pd.DataFrame({
    "feature": feature_cols,
    "coefficient": coef
}).sort_values(by="coefficient", ascending=False)

print("\n===== Feature Coefficients =====")
print(feature_importance)

# Save model and scaler
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

joblib.dump(model, model_dir / "logistic_model.pkl")
joblib.dump(scaler, model_dir / "scaler.pkl")

print("\nModels saved to 'models/' directory.")
